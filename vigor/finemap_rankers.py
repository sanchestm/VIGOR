"""Observed-data auxiliary fine-mapping rankers (no phenotype imputation).

Every ranker here uses each animal with at least one observed trait through the
same observed-data GLS loss as :func:`vigor.finemap_observed.observed_bayes_finemap`:

    f(B) = 1/(2n) (y - D B)' P (y - D B),

with ``P`` the residual projector of the per-missingness-pattern residual
covariance ``E`` after per-trait intercepts and covariates (``C``). Unobserved
cells contribute nothing; no cell is filled in. With ``kinship`` the phenotypes
are first LOCO-BLUP residualised (``y* = y - K P y G``, the 'approx' operator of
the Bayesian fit, including its calibrated per-trait scale), so the loss is the
fast approximation of the exact kinship GLS.

Coefficients are parametrised as ``B = Theta A`` with ``A'A = G`` (the genetic
covariance, lightly ridged) when ``G`` is supplied, otherwise ``A = diag(sd_y)``.
Penalties act on ``Theta``: the ridge term is ``tr(B G^-1 B')`` (the Gaussian
prior ``b_j ~ N(0, G/alpha)``, the observed-data analogue of the canonical-basis
ridge of the complete-case rankers) and the row norm ``||theta_j||`` is the
G-Mahalanobis norm of SNP ``j``'s effect vector.

Solvers are matrix free: each iteration applies ``P`` once (``O(n p t)``).
Ridge uses conjugate gradients, the sparse penalties FISTA with adaptive restart
and the nested SNP-row / LD-group proximal map. Hyper-parameters are chosen by
K-fold cross-validation over animals; the validation loss is the Mahalanobis
prediction error ``r' E_oo^-1 r`` on each validation animal's observed cells,
with fixed effects estimated on the training fold.

LightGBM is fitted per trait on the animals that observe it (covariate- and,
with kinship, BLUP-adjusted targets); out-of-fold SHAP is NaN for animal/trait
cells that were not observed.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .finemap_observed import _PatternPrecision, _observed_setup, _sym

__all__ = ["observed_ridge_finemap", "observed_elasticnet_finemap",
           "observed_sparse_group_finemap", "observed_lightgbm_finemap"]


# --------------------------------------------------------------------------- setup

def _ranker_setup(genotypes, traits, *, covariates, E, G, kinship, n_calibration, solver_tol, solver_maxiter):
    """Observed-data setup for rankers: always the pattern operator (iid, or 'approx' with kinship)."""
    su = _observed_setup(genotypes, traits, covariates=covariates, E=E, G=G, kinship=kinship, gls="approx",
                         n_calibration=n_calibration, solver_tol=solver_tol, solver_maxiter=solver_maxiter,
                         need_H=False)
    op = su.op
    # Working phenotype on observed cells: y (iid) or the BLUP-residualised y* (kinship).
    su.Yb = np.where(op.O, op.y, np.nan)
    return su


def _get_setup(setup, genotypes, traits, **kw):
    """Reuse a shared setup (built once by fine_map_region) or build one; a stored failure is re-raised."""
    if isinstance(setup, Exception):
        raise setup
    return setup if setup is not None else _ranker_setup(genotypes, traits, **kw)


def _trait_transform(su, G):
    """A with B = Theta A: Cholesky factor of G (A'A = G) or the observed trait SDs."""
    if G is not None:
        from .finemap_priors import trait_matrix
        Gu = _sym(trait_matrix(G, su.tnames, "G"))
        w, V = np.linalg.eigh(Gu)
        top = max(float(w.max()), 0.0)
        if top > 0:
            Gr = (V * np.maximum(w, 0.0)) @ V.T + 1e-3 * max(float(np.mean(np.diag(Gu))), top / su.t) * np.eye(su.t)
            return np.linalg.cholesky(_sym(Gr)).T, "G"
    with np.errstate(invalid="ignore"):
        sdy = np.nanstd(su.Yr, axis=0)
    sdy = np.where(np.isfinite(sdy) & (sdy > 0), sdy, 1.0)
    return np.diag(sdy), "trait_sd"


def _fold_operator(su, rows):
    op = _PatternPrecision(su.Yb[rows], su.E, su.C[rows])
    op.scale = np.asarray(su.op.scale, float).copy()
    return op


class _Problem:
    """Quadratic GLS loss in Theta: 1/2 Theta.H(Theta) - b.Theta (both divided by n)."""

    def __init__(self, Xs, op, A):
        self.Xs, self.op, self.A = Xs, op, A
        self.n = Xs.shape[0]
        self.b = (Xs.T @ op.apply(op.y)) @ A.T / self.n

    def hess(self, T):
        return (self.Xs.T @ self.op.apply(self.Xs @ (T @ self.A))) @ self.A.T / self.n

    def lipschitz(self, seed=0, iters=30):
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(self.b.shape)
        v /= max(np.linalg.norm(v), 1e-300)
        lam = 0.0
        for _ in range(int(iters)):
            w = self.hess(v)
            lam = float(np.linalg.norm(w))
            if lam <= 0:
                return 1e-12
            v = w / lam
        return 1.25 * lam  # power iteration underestimates; margin keeps FISTA stable


def _ridge_cg(prob, alpha, T0, *, tol=1e-6, maxiter=500):
    """Solve (H + alpha I) Theta = b by conjugate gradients (H symmetric PSD)."""
    T = np.zeros_like(prob.b) if T0 is None else T0.copy()
    R = prob.b - prob.hess(T) - alpha * T
    D = R.copy()
    rs = float(np.sum(R * R))
    stop = float(tol) * max(float(np.linalg.norm(prob.b)), 1e-300)
    it = 0
    while it < int(maxiter):
        if np.sqrt(rs) <= stop:
            break
        it += 1
        AD = prob.hess(D) + alpha * D
        a = rs / max(float(np.sum(D * AD)), 1e-300)
        T += a * D
        R -= a * AD
        rn = float(np.sum(R * R))
        D = R + (rn / rs) * D
        rs = rn
    return T, it


def _fista(prob, L, groups, lv, lg, lr, T0, *, max_iter=1000, tol=1e-5):
    """FISTA (adaptive restart) for f + lv sum_j ||theta_j|| + lg sum_g ||Theta_g||_F + lr/2 ||Theta||^2.

    The ridge term is kept in the smooth part (Lipschitz L + lr): the nested prox is
    applied with no ridge, so the solved objective does not depend on the step size.
    """
    from .multivariate import _prox_nested_ld_groups
    step = 1.0 / max(float(L) + float(lr), 1e-12)
    B = np.zeros_like(prob.b) if T0 is None else T0.copy()
    Z = B.copy()
    th = 1.0
    it = 0
    for it in range(1, int(max_iter) + 1):
        Bn = _prox_nested_ld_groups(Z - step * (prob.hess(Z) - prob.b + lr * Z), groups, step, lv, lg, 0.0)
        dB = Bn - B
        if float(np.sum((Z - Bn) * dB)) > 0:  # gradient-based restart
            th, Z = 1.0, Bn
        else:
            thn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * th * th))
            Z = Bn + ((th - 1.0) / thn) * dB
            th = thn
        B = Bn
        if np.max(np.abs(dB)) <= float(tol) * max(1.0, float(np.max(np.abs(B)))):
            break
    return B, it


def _mahalanobis(R, E):
    """(sum_i r_i' E_oo^-1 r_i, number of observed cells) over the finite cells of R."""
    O = np.isfinite(R)
    keys, inv = np.unique(O, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    tot = 0.0
    for g, key in enumerate(keys):
        o = np.flatnonzero(key)
        if not len(o):
            continue
        r = R[inv == g][:, o]
        tot += float(np.sum(r * np.linalg.solve(E[np.ix_(o, o)], r.T).T))
    return tot, int(O.sum())


def _folds(n, cv, random_state):
    from sklearn.model_selection import KFold
    k = min(int(cv), max(2, n // 20))
    return list(KFold(k, shuffle=True, random_state=random_state).split(np.arange(n)))


def _cv_path(su, A, folds, fit_path):
    """Sum over folds of the Mahalanobis validation loss for every point of a warm-started path.

    ``fit_path(prob)`` returns the list of Theta along the path for one training problem.
    """
    tot, cells = None, 0
    sc = np.asarray(su.op.scale, float)
    Ew = su.E / np.outer(sc, sc)  # training weights S E^-1 S = (S^-1 E S^-1)^-1
    for tr, va in folds:
        op = _fold_operator(su, tr)
        prob = _Problem(su.Xs[tr], op, A)
        path = fit_path(prob)
        losses = []
        for T in path:
            Bm = T @ A
            Rtr = su.Yb[tr] - su.Xs[tr] @ Bm
            U = op.fixed_effects(Rtr)
            Rva = su.Yb[va] - su.C[va] @ U.T - su.Xs[va] @ Bm
            loss, nc = _mahalanobis(Rva, Ew)
            losses.append(loss)
        cells += nc
        tot = np.asarray(losses) if tot is None else tot + np.asarray(losses)
    return tot / max(cells, 1)


def _output(su, A, T, rank_col, *, compute_shap, shap_mode, shap_nsamples, random_state, extra_cols=None):
    from .multivariate import _linear_shap_from_effects
    B = T @ A
    effect = np.linalg.norm(B, axis=1)
    cols = {"snp": su.snps, rank_col: effect}
    cols.update(extra_cols or {})
    rank = pd.DataFrame(cols).sort_values(rank_col, ascending=False)
    shp = None
    if compute_shap:
        shp = _linear_shap_from_effects(su.Xs, B, feature_names=su.snps, trait_names=su.tnames, mode=shap_mode,
                                        nsamples=shap_nsamples, random_state=random_state)
        rank = rank.merge(shp["ranking"], on="snp", how="left")
    O = np.isfinite(su.Yr)
    return {"coef": pd.DataFrame(B, index=su.snps, columns=su.tnames), "ranking": rank, "shap": shp,
            "likelihood": "observed", "precision": su.precision, "calibration": su.calibration,
            "n": int(su.n), "n_used_per_trait": pd.Series(O.sum(axis=0), index=su.tnames),
            "x_mean": su.mu, "x_scale": su.sd, "trait_transform": A}


def _alpha_max(prob, groups, vr, gr):
    """A penalty level at which Theta = 0 is optimal (row or group KKT bound; exact when gr = 0)."""
    g = np.linalg.norm(prob.b, axis=1)
    cands = []
    if vr > 0:
        cands.append(float(g.max()) / vr)
    if gr > 0 and groups:
        cands.append(max(float(np.linalg.norm(prob.b[ix])) for ix in groups) / gr)
    return max(min(cands) if cands else float(g.max()), 1e-12)


def _sparse_path(prob, groups, alphas, vr, gr, max_iter, tol, seed):
    L = prob.lipschitz(seed)
    T, out, iters = None, [], []
    for a in alphas:
        T, it = _fista(prob, L, groups, a * vr, a * gr, a * (1.0 - vr - gr), T, max_iter=max_iter, tol=tol)
        out.append(T)
        iters.append(it)
    return out, iters


def _labels_groups(snps, ld_groups):
    if ld_groups is None:
        lab = np.array([f"singleton_{i}" for i in range(len(snps))], dtype=object)
    else:
        if isinstance(ld_groups, pd.DataFrame):
            if "ld_group" not in ld_groups:
                return _labels_groups(snps, None)
            s = ld_groups["ld_group"].copy()
            s.index = s.index.astype(str)
            lab = s.reindex(snps).to_numpy(object)
        elif isinstance(ld_groups, pd.Series):
            s = ld_groups.copy()
            s.index = s.index.astype(str)
            lab = s.reindex(snps).to_numpy(object)
        else:
            lab = np.asarray(ld_groups, dtype=object)
            if lab.shape != (len(snps),):
                raise ValueError("ld_groups must give one label per variant")
        miss = pd.isna(lab)
        lab = np.where(miss, np.array([f"singleton_{i}" for i in range(len(snps))], dtype=object), lab).astype(str)
    return lab, [np.flatnonzero(lab == g) for g in pd.unique(lab)]


# --------------------------------------------------------------------------- linear rankers

def observed_ridge_finemap(genotypes, traits, *, G=None, E=None, kinship=None, covariates=None, alphas=None, cv=4,
                           random_state=0, compute_shap=True, shap_mode="interventional", shap_nsamples=512,
                           n_calibration=32, solver_tol=1e-8, solver_maxiter=1000, cg_tol=1e-6, cg_maxiter=500, setup=None):
    """Observed-data multi-trait ridge: penalty ``alpha/2 tr(B G^-1 B')`` on the GLS loss.

    ``alphas`` are relative to the loss Lipschitz bound (1.25 x the largest eigenvalue of
    the scaled Hessian, by power iteration; default ``logspace(-4, 0, 13)``). ``setup``
    is an internal shared setup (``fine_map_region`` builds it once for all rankers;
    the data arguments are then ignored). Returns the keys of
    :func:`vigor.multivariate.multitrait_ridge_finemap` that apply (``coef``,
    ``ranking`` with ``ridge_l2``, ``alpha``, ``cv_mse``, ``shap``) plus
    ``likelihood='observed'``, ``precision``, ``n_used_per_trait`` and
    ``trait_transform``. ``cv_mse`` is the Mahalanobis prediction loss per observed cell.
    """
    su = _get_setup(setup, genotypes, traits, covariates=covariates, E=E, G=G, kinship=kinship,
                    n_calibration=n_calibration, solver_tol=solver_tol, solver_maxiter=solver_maxiter)
    A, basis = _trait_transform(su, G)
    rel = np.logspace(-4, 0, 13) if alphas is None else np.asarray(alphas, float).ravel()
    if not len(rel) or (rel <= 0).any():
        raise ValueError("alphas must be positive")
    rel = np.sort(rel)[::-1]
    full = _Problem(su.Xs, su.op, A)
    Lf = full.lipschitz(random_state)

    def path(prob):
        Lp = prob.lipschitz(random_state)
        T, out = None, []
        for r in rel:
            T, _ = _ridge_cg(prob, r * Lp, T, tol=cg_tol, maxiter=cg_maxiter)
            out.append(T)
        return out

    scores = _cv_path(su, A, _folds(su.n, cv, random_state), path)
    best = int(np.argmin(scores))
    T, nit = _ridge_cg(full, rel[best] * Lf, None, tol=cg_tol, maxiter=cg_maxiter)
    out = _output(su, A, T, "ridge_l2", compute_shap=compute_shap, shap_mode=shap_mode,
                  shap_nsamples=shap_nsamples, random_state=random_state)
    out.update(alpha=float(rel[best]), cv_mse=pd.Series(scores, index=rel), n_iter=int(nit), trait_basis=basis)
    return out


def observed_elasticnet_finemap(genotypes, traits, *, G=None, E=None, kinship=None, covariates=None,
                                l1_ratio=(.5, .9), alphas=10, alpha_min_ratio=1e-3, cv=4, random_state=0,
                                max_iter=1000, tol=1e-5, compute_shap=True, shap_mode="interventional",
                                shap_nsamples=512, n_calibration=32, solver_tol=1e-8, solver_maxiter=1000, setup=None):
    """Observed-data multi-task elastic net (SNP-row group lasso + ridge on Theta).

    Penalty ``alpha (l1 sum_j ||theta_j|| + (1-l1)/2 ||Theta||^2)``; ``alphas`` is the
    path length (or explicit levels) from the all-zero level ``alpha_max`` down to
    ``alpha_min_ratio alpha_max``. Ranking column ``elasticnet_l2`` and ``selected``.
    """
    su = _get_setup(setup, genotypes, traits, covariates=covariates, E=E, G=G, kinship=kinship,
                    n_calibration=n_calibration, solver_tol=solver_tol, solver_maxiter=solver_maxiter)
    A, basis = _trait_transform(su, G)
    full = _Problem(su.Xs, su.op, A)
    l1s = [float(v) for v in np.atleast_1d(l1_ratio)]
    if any(not 0 < v <= 1 for v in l1s):
        raise ValueError("l1_ratio values must lie in (0, 1]")
    explicit = not np.isscalar(alphas)
    folds = _folds(su.n, cv, random_state)
    best = (np.inf, None, None, None)
    table = {}
    for l1 in l1s:
        if explicit:
            grid = np.sort(np.asarray(alphas, float).ravel())[::-1]
        else:
            amax = _alpha_max(full, [], l1, 0.0)
            grid = amax * np.logspace(0, np.log10(float(alpha_min_ratio)), int(alphas))
        sc = _cv_path(su, A, folds, lambda prob, g=grid, l=l1: _sparse_path(
            prob, [], g, l, 0.0, max_iter, tol, random_state)[0])
        table[l1] = pd.Series(sc, index=grid)
        k = int(np.argmin(sc))
        if sc[k] < best[0]:
            best = (float(sc[k]), l1, grid, k)
    if best[1] is None:
        raise ValueError("elastic-net cross-validation produced no finite loss")
    _, l1, grid, k = best
    path, iters = _sparse_path(full, [], grid[:k + 1], l1, 0.0, max_iter, tol, random_state)
    T = path[-1]
    eff = np.linalg.norm(T @ A, axis=1)
    out = _output(su, A, T, "elasticnet_l2", compute_shap=compute_shap, shap_mode=shap_mode,
                  shap_nsamples=shap_nsamples, random_state=random_state, extra_cols={"selected": eff > 1e-12})
    out.update(alpha=float(grid[k]), l1_ratio=float(l1),
               cv_mse=pd.concat(table, names=["l1_ratio", "alpha"]), n_iter=int(iters[-1]), trait_basis=basis)
    return out


def observed_sparse_group_finemap(genotypes, traits, *, G=None, E=None, kinship=None, covariates=None,
                                  ld_groups=None, alpha_grid=None, n_alphas=10, alpha_min_ratio=1e-3,
                                  variant_ratio=.45, group_ratio=.35, cv=4, random_state=0, max_iter=1000,
                                  tol=1e-5, compute_shap=True, shap_mode="ld", shap_nsamples=512,
                                  n_calibration=32, solver_tol=1e-8, solver_maxiter=1000, setup=None):
    """Observed-data sparse-group elastic net with LD groups as the outer sparsity unit.

    Penalty ``alpha (vr sum_j ||theta_j|| + gr sum_g ||Theta_g||_F + (1-vr-gr)/2 ||Theta||^2)``.
    ``ld_groups``: per-variant labels (array aligned to the genotype columns, a Series
    indexed by SNP, or an ``ld_clusters`` frame with ``ld_group``); unlabelled variants
    are singletons. Ranking columns ``sparse_group_l2``, ``selected``, ``ld_group``.
    """
    vr, gr = float(variant_ratio), float(group_ratio)
    if vr < 0 or gr < 0 or vr + gr > 1 or vr + gr == 0:
        raise ValueError("variant_ratio and group_ratio must be >=0, not both 0, and sum <= 1")
    su = _get_setup(setup, genotypes, traits, covariates=covariates, E=E, G=G, kinship=kinship,
                    n_calibration=n_calibration, solver_tol=solver_tol, solver_maxiter=solver_maxiter)
    A, basis = _trait_transform(su, G)
    labels, groups = _labels_groups(su.snps, ld_groups)
    full = _Problem(su.Xs, su.op, A)
    if alpha_grid is None:
        grid = _alpha_max(full, groups, vr, gr) * np.logspace(0, np.log10(float(alpha_min_ratio)), int(n_alphas))
    else:
        grid = np.sort(np.asarray(alpha_grid, float).ravel())[::-1]
    sc = _cv_path(su, A, _folds(su.n, cv, random_state),
                  lambda prob: _sparse_path(prob, groups, grid, vr, gr, max_iter, tol, random_state)[0])
    k = int(np.argmin(sc))
    path, iters = _sparse_path(full, groups, grid[:k + 1], vr, gr, max_iter, tol, random_state)
    T = path[-1]
    eff = np.linalg.norm(T @ A, axis=1)
    out = _output(su, A, T, "sparse_group_l2", compute_shap=compute_shap, shap_mode=shap_mode,
                  shap_nsamples=shap_nsamples, random_state=random_state,
                  extra_cols={"selected": eff > 1e-10, "ld_group": labels})
    out.update(alpha=float(grid[k]), variant_ratio=vr, group_ratio=gr, cv_mse=pd.Series(sc, index=grid),
               n_iter=int(iters[-1]), trait_basis=basis)
    return out


# --------------------------------------------------------------------------- LightGBM

def observed_lightgbm_finemap(genotypes, traits, *, G=None, E=None, kinship=None, covariates=None, n_splits=5,
                              random_state=0, model_kwargs=None, sparse_top_k=None, min_animals=20,
                              n_calibration=32, solver_tol=1e-8, solver_maxiter=1000, setup=None):
    """Per-trait cross-fitted LightGBM on the animals that observe each trait (OOF TreeSHAP).

    Targets are the observed cells minus the GLS fixed effects (and, with kinship, the
    LOCO-BLUP), so no cell is imputed. Traits observed in fewer than ``min_animals``
    animals are skipped (reported in ``skipped_traits``). ``oof_shap`` is
    (n_used, p, t) with NaN where the animal does not observe the trait; ranking
    columns ``mean_abs_oof_shap`` and ``selection_frequency`` as in
    :func:`vigor.multivariate.lightgbm_multitrait_finemap`.
    """
    from .multivariate import _fit_single_residual_model, _tree_pred_contrib
    from sklearn.model_selection import KFold
    su = _get_setup(setup, genotypes, traits, covariates=covariates, E=E, G=G, kinship=kinship,
                    n_calibration=n_calibration, solver_tol=solver_tol, solver_maxiter=solver_maxiter)
    U = su.op.fixed_effects(su.Yb)
    Yt = np.where(np.isfinite(su.Yb), su.Yb - su.C @ U.T, np.nan)
    n, p, t = su.n, su.p, su.t
    rs = 0 if random_state is None else int(random_state)
    kw = {} if model_kwargs is None else dict(model_kwargs)
    method = "lightgbm_selected" if sparse_top_k is not None else "lightgbm"
    if sparse_top_k is not None:
        kw.setdefault("top_k", int(sparse_top_k))
    S = np.full((n, p, t), np.nan, np.float32)
    P = np.full((n, t), np.nan)
    models, skipped = {}, []
    sel_count = np.zeros((p, t))
    sel_denom = np.zeros(t)
    for u in range(t):
        ids = np.flatnonzero(np.isfinite(Yt[:, u]))
        if len(ids) < max(int(min_animals), 4):
            skipped.append(su.tnames[u])
            continue
        k = min(int(n_splits), max(2, len(ids) // 20))
        for fold, (tr, va) in enumerate(KFold(k, shuffle=True, random_state=rs + u).split(ids)):
            itr, iva = ids[tr], ids[va]
            mdl = _fit_single_residual_model(method, su.Xs[itr], Yt[itr, u], random_state=rs + 100 * u + fold,
                                             n_components=8, model_kwargs=kw)
            S[iva, :, u] = _tree_pred_contrib(mdl, su.Xs[iva])[:, :-1]
            P[iva, u] = mdl.predict(su.Xs[iva])
            if hasattr(mdl, "selected_indices_"):
                sel_count[np.asarray(mdl.selected_indices_, int), u] += 1
                sel_denom[u] += 1
        models[su.tnames[u]] = _fit_single_residual_model(method, su.Xs[ids], Yt[ids, u],
                                                          random_state=rs + 1000 + u,
                                                          n_components=8, model_kwargs=kw)
    if not models:
        raise ValueError("no trait has enough observed animals for LightGBM")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        imp = np.nanmean(np.abs(S), axis=(0, 2))
    imp = np.where(np.isfinite(imp), imp, 0.0)
    if sparse_top_k is not None:
        fr = np.divide(sel_count, sel_denom[None, :], out=np.full_like(sel_count, np.nan), where=sel_denom[None, :] > 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sf = np.nan_to_num(np.nanmean(fr, axis=1))
    else:
        sf = np.ones(p)
    rank = pd.DataFrame({"snp": su.snps, "mean_abs_oof_shap": imp, "selection_frequency": sf}).sort_values(
        "mean_abs_oof_shap", ascending=False)
    return {"models": models, "oof_prediction": pd.DataFrame(P, index=su.idx, columns=su.tnames),
            "oof_shap": S, "ranking": rank, "adjusted_target": pd.DataFrame(Yt, index=su.idx, columns=su.tnames),
            "likelihood": "observed", "precision": su.precision, "skipped_traits": skipped,
            "n_used_per_trait": pd.Series(np.isfinite(Yt).sum(axis=0), index=su.tnames),
            "x_mean": su.mu, "x_scale": su.sd, "rows": su.rows,
            "sparse_top_k": None if sparse_top_k is None else int(sparse_top_k)}
