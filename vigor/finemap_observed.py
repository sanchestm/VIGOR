"""Observed-data multi-trait fine mapping (missing phenotypes, covariates, kinship).

Likelihood
----------
With observed phenotype cells ``y_o``, observed-data covariance ``V_o`` and the
GLS residual projector ``P = V^-1 - V^-1 C (C'V^-1 C)^+ C'V^-1`` (per-trait
intercepts and covariates in ``C``), SNP ``j`` enters through ``D_j`` (its
standardized dosage placed on each observed cell of each trait). The regional
log-likelihood ratio is ``sum_j b_j' s_j - 1/2 sum_jk b_j' H_jk b_k`` with
``s_j = D_j' P y`` and ``H_jk = D_j' P D_k``. IBSS uses these sufficient
statistics. Cross-SNP blocks are never stored: the conditional score of
effect ``l`` is ``s - D'PD(B - B_l)``, one application of ``P`` per update.
Single-effect Bayes factors use the Woodbury form with ``W = B B'``,
``log BF = -1/2 log|I + B'HB| + 1/2 r'B(I + B'HB)^-1 B'r``, valid for singular
and low-rank priors.

Precision operators
-------------------
iid     rows independent with residual covariance E (fixed at the null fit):
        exact per missingness-pattern blocks plus the fixed-effect projection.
exact   ``V = sum_c K_c (x) G_c + I (x) E`` via :func:`vigor.gwas.exact.prepare_score_null`
        (spectral rotation for complete data, block PCG otherwise); exact
        ``H_jj`` costs about ``t`` covariance solves per SNP.
approx  LOCO-BLUP residualisation ``y* = y - K P y G`` followed by the iid
        pattern operator with E, with a per-trait scale calibrated so its
        ``H_jj`` diagonal matches the exact one on spread calibration SNPs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .finemap_priors import loadings_frame, trait_matrix

__all__ = ["observed_bayes_finemap", "estimate_residual_covariance"]


def _sym(a):
    return 0.5 * (a + np.swapaxes(a, -1, -2))


def _design(index, covariates):
    """Intercept plus covariates; labelled covariates are aligned to ``index``, arrays by position."""
    n = len(index)
    if covariates is None:
        return np.ones((n, 1)), None
    if isinstance(covariates, (pd.DataFrame, pd.Series)):
        C = pd.DataFrame(covariates)
        C.index = C.index.map(str)
        C = C.reindex(pd.Index(index).map(str))
    else:
        C = pd.DataFrame(np.asarray(covariates, float).reshape(n, -1) if np.size(covariates) else np.zeros((n, 0)))
        if len(C) != n:
            raise ValueError("covariates must have one row per animal")
    C = C.apply(pd.to_numeric, errors="raise").astype(float)
    # NaN rows are returned as-is; callers drop them (animals without phenotypes may lack covariates).
    return np.column_stack([np.ones(n), C.to_numpy()]), C


def estimate_residual_covariance(Y, covariates=None, *, floor=1e-6):
    """Pairwise-complete residual covariance of covariate-adjusted traits, projected to PSD.

    Used as the fixed E of the observed-data likelihood when no null-model fit
    is supplied (valid for unrelated animals; with kinship pass the
    genome-wide G/E of :func:`vigor.genetic_varcov_PSD` instead).
    """
    Ya = pd.DataFrame(Y).astype(float)
    C, _ = _design(Ya.index, covariates)
    if not np.isfinite(C).all():
        raise ValueError("covariates must be finite for every animal")
    R = Ya.copy()
    for k in Ya.columns:
        o = Ya[k].notna().to_numpy()
        if o.sum() <= C.shape[1]:
            raise ValueError(f"trait {k!r} has too few observations")
        beta = np.linalg.lstsq(C[o], Ya.loc[o, k].to_numpy(), rcond=None)[0]
        R.loc[o, k] = Ya.loc[o, k].to_numpy() - C[o] @ beta
    S = R.cov(min_periods=3)
    if S.isna().any().any():
        raise ValueError("some trait pairs share fewer than 3 animals; supply E explicitly")
    S = S.to_numpy()
    w, V = np.linalg.eigh(_sym(S))
    return _sym((V * np.maximum(w, float(floor) * max(float(np.mean(np.diag(S))), 1e-300))) @ V.T)


class _PatternPrecision:
    """Exact GLS projector for independent rows with residual covariance E on observed cells."""

    def __init__(self, Y, E, C):
        Y = np.asarray(Y, float)
        self.n, self.t = Y.shape
        self.O = np.isfinite(Y)
        self.y = np.where(self.O, Y, 0.0)
        self.C = C
        keys, inv = np.unique(self.O, axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        self.rows, self.P = [], []
        for g in range(len(keys)):
            o = np.flatnonzero(keys[g])
            if not len(o):
                continue
            Pg = np.zeros((self.t, self.t))
            Pg[np.ix_(o, o)] = np.linalg.inv(E[np.ix_(o, o)])
            self.rows.append(np.flatnonzero(inv == g))
            self.P.append(_sym(Pg))
        self.Pstack = np.asarray(self.P)
        qc = C.shape[1]
        F = np.zeros((self.t * qc, self.t * qc))
        for r, Pg in zip(self.rows, self.P):
            F += np.kron(Pg, C[r].T @ C[r])
        self.Finv = np.linalg.pinv(_sym(F), rcond=1e-12)
        self.scale = np.ones(self.t)

    def _vinv(self, Z):
        out = np.zeros_like(Z)
        for r, Pg in zip(self.rows, self.P):
            out[r] = Z[r] @ Pg
        return out

    def apply(self, Z):
        """P (scaled) applied to an n x t cell matrix; unobserved cells are ignored and returned 0."""
        Zs = np.where(self.O, Z, 0.0) * self.scale[None, :]
        V = self._vinv(Zs)
        w = (self.C.T @ V).T.ravel()  # index trait * q + covariate
        U = (self.Finv @ w).reshape(self.t, self.C.shape[1])
        out = V - self._vinv(np.where(self.O, self.C @ U.T, 0.0))
        return out * self.scale[None, :]

    def fixed_effects(self, Z):
        """GLS fixed-effect coefficients (t x q: intercept, covariates per trait) for cell residuals Z.

        Same estimate that :meth:`apply` projects out, returned in the units of ``Z``
        (``apply`` works on ``scale``-multiplied cells), so ``Z - C @ U.T`` is the residual.
        """
        V = self._vinv(np.where(self.O, Z, 0.0) * self.scale[None, :])
        w = (self.C.T @ V).T.ravel()
        return (self.Finv @ w).reshape(self.t, self.C.shape[1]) / self.scale[:, None]

    def hdiag(self, Xs):
        """H_jj = D_j' P D_j for every column of the standardized genotypes (p x t x t)."""
        X2 = np.stack([np.einsum("ij,ij->j", Xs[r], Xs[r]) for r in self.rows])  # G x p
        Zg = np.stack([self.C[r].T @ Xs[r] for r in self.rows])  # G x q x p
        H = np.einsum("gj,gkl->jkl", X2, self.Pstack, optimize=True)
        A = np.einsum("gkl,gaj->jkal", self.Pstack, Zg, optimize=True)
        p = Xs.shape[1]
        A = A.reshape(p, self.t * self.C.shape[1], self.t)
        H = H - np.einsum("jmk,mn,jnl->jkl", A, self.Finv, A, optimize=True)
        return _sym(H * self.scale[None, :, None] * self.scale[None, None, :])


class _ExactPrecision:
    """GLS with kinship through the exact score null (shared with mvGWAS)."""

    def __init__(self, Ydf, K, G, E, covariates, solver_tol, solver_maxiter):
        from .gwas.exact import prepare_score_null
        self.null = prepare_score_null(Ydf, K, G, E, covariates=covariates, solver_tol=solver_tol,
                                       solver_maxiter=solver_maxiter, work_dtype="float64")
        self.n, self.t = Ydf.shape
        self.O = np.isfinite(Ydf.to_numpy(float))
        self.y = np.where(self.O, Ydf.to_numpy(float), 0.0)
        self.obs = np.asarray(self.null.observed)

    def apply(self, Z):
        vec = np.asarray(Z, float).ravel()[self.obs]
        out = np.zeros(self.n * self.t)
        out[self.obs] = self.null.project(vec)
        return out.reshape(self.n, self.t)

    def hdiag_and_score(self, Xs, chunk=256):
        from .gwas.exact import _generic_scores, _spectral_scores, _spectral_state
        sp = _spectral_state(self.null)
        b = np.eye(self.t)
        H, S = [], []
        for a in range(0, Xs.shape[1], chunk):
            xc = np.ascontiguousarray(Xs[:, a:a + chunk])[:, :, None]
            fin = np.ones(xc.shape, bool)
            u, info, _ = (_spectral_scores(sp, xc, fin, b) if sp is not None
                          else _generic_scores(self.null, xc, fin, b))
            H.append(info)
            S.append(u)
        return _sym(np.concatenate(H)), np.concatenate(S)

    def blup(self):
        """Genetic BLUP on all animals, sum_c K_c (P y) G_c (n x t)."""
        dual = self.null.dual
        g = np.zeros_like(dual)
        for name, kern in self.null.kernels.items():
            g += np.asarray(kern.dot(dual, np.float64)) @ np.asarray(self.null.covariances[name], float)
        return g


def _prior_factors(H, covs, rel_tol=1e-10):
    """Per prior: (logdet (p,), U (p,t,r), trace c (p,)) with S = U U' = B (I+B'HB)^-1 B'."""
    out = []
    for W in covs:
        w, V = np.linalg.eigh(_sym(np.asarray(W, float)))
        keep = w > rel_tol * max(float(w.max()), 0.0) if w.max() > 0 else np.zeros(len(w), bool)
        if not keep.any():
            out.append(None)  # null component: log BF 0, zero effect
            continue
        B = V[:, keep] * np.sqrt(w[keep])[None, :]
        r = B.shape[1]
        M = np.eye(r)[None] + np.einsum("ar,jab,bs->jrs", B, H, B, optimize=True)
        Lc = np.linalg.cholesky(_sym(M))
        logdet = 2.0 * np.log(np.diagonal(Lc, axis1=1, axis2=2)).sum(axis=1)
        Ut = np.linalg.solve(Lc, np.broadcast_to(B.T, (H.shape[0], r, B.shape[0])))  # L^-1 B'
        U = np.swapaxes(Ut, 1, 2)  # (p, t, r)
        c = np.einsum("jtr,jts,jsr->j", U, H, U, optimize=True)
        out.append((logdet, U, c))
    return out


def _single_effect(r, H, comps, logpi, logqw):
    p, t = r.shape
    Q = len(comps)
    lbf = np.zeros((p, Q))
    means = []
    for q, comp in enumerate(comps):
        if comp is None:
            means.append(None)
            continue
        logdet, U, _ = comp
        t1 = np.einsum("jtr,jt->jr", U, r, optimize=True)
        lbf[:, q] = -0.5 * logdet + 0.5 * np.sum(t1 * t1, axis=1)
        means.append(np.einsum("jtr,jr->jt", U, t1, optimize=True))
    joint = lbf + logqw[None, :]
    logbf = logsumexp(joint, axis=1)
    gamma = np.exp(joint - logbf[:, None])
    evidence = float(logsumexp(logpi + logbf))
    alpha = np.exp(logpi + logbf - evidence)
    mean = np.zeros((p, t))
    ex2 = np.zeros(p)
    for q, comp in enumerate(comps):
        if comp is None:
            continue
        m = means[q]
        mean += gamma[:, q, None] * m
        mHm = np.einsum("jt,jts,js->j", m, H, m, optimize=True)
        ex2 += gamma[:, q] * (comp[2] + mHm)
    return alpha, mean, evidence, alpha @ gamma, gamma, float(alpha @ ex2)


def _calibration_columns(sd, n_cal):
    ok = np.flatnonzero(sd > 1e-8)
    if not len(ok):
        return ok
    k = min(int(n_cal), len(ok))
    return ok[np.unique(np.linspace(0, len(ok) - 1, k).round().astype(int))]


def _observed_setup(genotypes, traits, *, covariates=None, E=None, G=None, kinship=None, gls="approx",
                    n_calibration=32, solver_tol=1e-8, solver_maxiter=1000, need_H=True):
    """Shared observed-data setup: analysed rows, standardized genotypes, GLS operator, score (and H).

    Rows are animals with at least one observed trait and finite covariates. Returns a
    namespace with ``snps, tnames, rows, idx, Xs, mu, sd, sd_raw, Yr, C, op, s, H,
    precision, calibration, E`` (E fixed at the null fit, or estimated once when unrelated).
    """
    from types import SimpleNamespace
    Xdf = genotypes if isinstance(genotypes, pd.DataFrame) else pd.DataFrame(np.asarray(genotypes, float))
    Ydf = traits if isinstance(traits, pd.DataFrame) else pd.DataFrame(np.asarray(traits, float))
    if Ydf.ndim == 1:
        Ydf = Ydf.to_frame()
    if len(Xdf) != len(Ydf):
        raise ValueError("genotypes and traits need the same rows")
    if isinstance(genotypes, pd.DataFrame) and isinstance(traits, pd.DataFrame) and not Xdf.index.equals(Ydf.index):
        raise ValueError("genotype and phenotype sample labels/order must match")
    snps = [str(c) for c in Xdf.columns] if isinstance(genotypes, pd.DataFrame) else [f"v{j}" for j in range(Xdf.shape[1])]
    tnames = [str(c) for c in Ydf.columns] if isinstance(traits, pd.DataFrame) else [f"trait{j}" for j in range(Ydf.shape[1])]
    if len(set(snps)) != len(snps):
        raise ValueError("variant labels must be unique")
    Yv = Ydf.to_numpy(float)
    if np.isinf(Yv).any():
        raise ValueError("phenotypes must be finite or NaN")
    rows = np.isfinite(Yv).any(axis=1)
    C_all, _ = _design(Ydf.index, covariates)
    rows &= np.isfinite(C_all).all(axis=1)
    if rows.sum() < 3:
        raise ValueError("too few animals with an observed trait")
    Xr = Xdf.to_numpy(float)[rows]
    if np.isinf(Xr).any():
        raise ValueError("infinite genotype dosage is not supported")
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(Xr, axis=0)
    if not np.isfinite(mu).all():
        raise ValueError("an entirely missing genotype column among analysed animals")
    Xi = np.where(np.isfinite(Xr), Xr, mu[None, :])
    sd_raw = Xi.std(axis=0)
    sd = np.where(sd_raw > 1e-8, sd_raw, 1.0)
    Xs = (Xi - mu) / sd
    Xs[:, sd_raw <= 1e-8] = 0.0
    Yr = Yv[rows]
    n, p = Xs.shape
    t = Yr.shape[1]
    if np.isfinite(Yr).sum(axis=0).min() < 2:
        raise ValueError("every trait needs at least two observed animals")
    C = C_all[rows]
    idx = Ydf.index[rows]
    calibration = None
    if kinship is None:
        Eu = estimate_residual_covariance(pd.DataFrame(Yr, columns=tnames),
                                          None if covariates is None else C[:, 1:]) if E is None else trait_matrix(E, tnames, "E")
        op = _PatternPrecision(Yr, Eu, C)
        precision = "iid"
        s = Xs.T @ op.apply(op.y)
        H = op.hdiag(Xs) if need_H else None
    else:
        if G is None or E is None:
            raise ValueError("kinship needs the genome-wide G and E of the null fit")
        if gls not in {"exact", "approx"}:
            raise ValueError("gls must be 'exact' or 'approx'")
        Eu = trait_matrix(E, tnames, "E")
        Gu = trait_matrix(G, tnames, "G")
        sid = pd.Index(idx).map(str)
        if not sid.is_unique:
            raise ValueError("animal labels must be unique")
        if isinstance(kinship, pd.DataFrame):
            K = kinship.copy()
            K.index = K.index.map(str)
            K.columns = K.columns.map(str)
            K = K.reindex(index=sid, columns=sid)
            if K.isna().any().any():
                raise ValueError("kinship does not cover every analysed animal")
        else:
            Ka = np.asarray(kinship, float)
            if Ka.shape != (len(Ydf), len(Ydf)):
                raise ValueError("kinship must be n x n aligned to the phenotype rows")
            K = pd.DataFrame(Ka[np.ix_(rows, rows)], index=sid, columns=sid)
        Ylab = pd.DataFrame(Yr, index=sid, columns=tnames)
        cov_df = None if C.shape[1] == 1 else pd.DataFrame(C[:, 1:], index=sid)
        ex = _ExactPrecision(Ylab, K, pd.DataFrame(Gu, index=tnames, columns=tnames),
                             pd.DataFrame(Eu, index=tnames, columns=tnames), cov_df, solver_tol, solver_maxiter)
        if gls == "exact":
            op = ex
            precision = "exact"
            if need_H:
                H, s = ex.hdiag_and_score(Xs)
            else:
                H, s = None, Xs.T @ np.asarray(ex.null.dual, float)
        else:
            ystar = np.where(np.isfinite(Yr), Yr - ex.blup(), np.nan)
            op = _PatternPrecision(ystar, Eu, C)
            cols = _calibration_columns(sd_raw, n_calibration)
            if len(cols):
                Hx, _ = ex.hdiag_and_score(Xs[:, cols])
                Ha = op.hdiag(Xs[:, cols])
                da = np.einsum("jkk->k", Ha)
                dx = np.einsum("jkk->k", Hx)
                gam = np.where(da > 0, dx / np.where(da > 0, da, 1.0), 1.0)
                op.scale = np.sqrt(np.clip(gam, 1e-12, None))
                Hs = op.hdiag(Xs[:, cols])
                rel = np.linalg.norm(Hs - Hx, axis=(1, 2)) / np.maximum(np.linalg.norm(Hx, axis=(1, 2)), 1e-300)
                with np.errstate(divide="ignore", invalid="ignore"):
                    dl = np.abs(np.log(np.einsum("jkk->jk", Hs) / np.einsum("jkk->jk", Hx)))
                calibration = {"n_snps": int(len(cols)), "trait_scale": dict(zip(tnames, map(float, gam))),
                               "median_relative_frobenius_error": float(np.median(rel)),
                               "median_abs_log_diag_ratio": float(np.nanmedian(dl))}
            precision = "approx"
            # With y* = y - (K x G) P y, the E-only GLS projector gives P_E y* = P y exactly
            # (C'P y = 0 makes the fixed-effect estimates coincide), so the score is the
            # exact D'P y. Only H and the cross-SNP products use the calibrated operator.
            s = Xs.T @ np.asarray(ex.null.dual, float)
            H = op.hdiag(Xs) if need_H else None
    return SimpleNamespace(snps=snps, tnames=tnames, rows=rows, idx=idx, Xs=Xs, mu=mu, sd=sd, sd_raw=sd_raw,
                           Yr=Yr, C=C, op=op, s=s, H=H, precision=precision, calibration=calibration, E=Eu,
                           n=n, p=p, t=t)


def observed_bayes_finemap(genotypes, traits, family, *, prior_weights=None, mixture_weights=None, L=10,
                           coverage=.95, max_iter=100, tol=1e-5, covariates=None, E=None, G=None, kinship=None,
                           gls="approx", n_calibration=32, solver_tol=1e-8, solver_maxiter=1000,
                           mixture_weight_mode="global", weight_pseudocount=1.0, ld_r=None, ld_r2=None,
                           cs_min_logbf=np.log(10.), cs_min_abs_r=.5, min_nonnull_mass=.5,
                           factor_loadings=None):
    """Sum-of-single-effects fine mapping on the observed-data GLS likelihood.

    Uses every animal with at least one observed trait (no complete-case
    deletion and no imputation of phenotypes). Without ``kinship`` rows are
    independent with residual covariance ``E`` (estimated once by
    :func:`estimate_residual_covariance` when not supplied); with
    ``kinship`` (the LOCO GRM of the region's chromosome) ``G`` and ``E`` are
    required and ``gls`` selects 'exact' or 'approx'. ``family`` is a
    :class:`vigor.finemap_priors.PriorFamily` in trait units.

    Returns
    -------
    dict
        Same keys as :func:`vigor.multivariate.multitrait_bayes_finemap` plus
        ``likelihood='observed'``, ``precision``, ``n_used_per_trait``,
        ``alpha_nonnull``, ``prior_responsibilities``, factor outputs and, for
        'approx', ``calibration``.
    """
    from .multivariate import credible_set_idx
    su = _observed_setup(genotypes, traits, covariates=covariates, E=E, G=G, kinship=kinship, gls=gls,
                         n_calibration=n_calibration, solver_tol=solver_tol, solver_maxiter=solver_maxiter)
    snps, tnames, rows, Xs, mu, sd, sd_raw, Yr = su.snps, su.tnames, su.rows, su.Xs, su.mu, su.sd, su.sd_raw, su.Yr
    n, p, t, op, s, H, precision, calibration, Eu = su.n, su.p, su.t, su.op, su.s, su.H, su.precision, su.calibration, su.E
    if len(family.trait_names) != t:
        raise ValueError("prior family traits do not match the phenotypes")
    Wlist = family.covariances
    Q = len(Wlist)
    qw = np.asarray(family.init_weights if mixture_weights is None else mixture_weights, float)
    if qw.shape != (Q,) or (qw < 0).any() or not qw.sum() > 0:
        raise ValueError("mixture weights must be nonnegative and aligned to the prior family")
    qw = qw / qw.sum()
    pi = np.ones(p) if prior_weights is None else np.asarray(prior_weights, float)
    if pi.shape != (p,) or (pi < 0).any() or not pi.sum() > 0:
        raise ValueError("prior weights must be nonnegative and aligned to the SNPs")
    pi = pi / pi.sum()
    logpi = np.full(p, -np.inf)
    np.log(pi, out=logpi, where=pi > 0)
    logqw = np.full(Q, -np.inf)
    np.log(qw, out=logqw, where=qw > 0)
    null_index = family.names.index("null") if "null" in family.names else None
    comps = _prior_factors(H, Wlist)

    def dtpd(B):
        return Xs.T @ op.apply(np.where(op.O, Xs @ B, 0.0))

    Lc = int(L)
    alpha = np.tile(pi, (Lc, 1))
    bbar = np.zeros((Lc, p, t))
    means = np.zeros((Lc, p, t))
    hmat = np.zeros((Lc, p, t))
    g = np.zeros((p, t))
    kl = np.zeros(Lc)
    ex2 = np.zeros(Lc)
    resp = np.zeros((Lc, Q))
    null_resp = np.zeros((Lc, p))
    evid = np.zeros(Lc)
    weight_logprior = 0.0
    trace, converged = [], False
    from .finemap_ibss import _mixture_m_step
    for it in range(int(max_iter)):
        old_alpha = alpha.copy()
        for ell in range(Lc):
            r = s - g + hmat[ell]
            alpha[ell], means[ell], evid[ell], resp[ell], gam, ex2[ell] = _single_effect(r, H, comps, logpi, logqw)
            if null_index is not None:
                null_resp[ell] = gam[:, null_index]
            bnew = alpha[ell][:, None] * means[ell]
            hnew = dtpd(bnew)
            g += hnew - hmat[ell]
            hmat[ell] = hnew
            bbar[ell] = bnew
            kl[ell] = float(np.sum(bnew * r)) - 0.5 * ex2[ell] - evid[ell]
        if mixture_weight_mode == "global":
            new_w, weight_logprior = _mixture_m_step(resp.sum(0), np.asarray(family.init_weights, float)
                                                     if mixture_weights is None else qw, weight_pseudocount)
            new_log = np.full(Q, -np.inf)
            np.log(new_w, out=new_log, where=new_w > 0)
            live = np.isfinite(new_log) & np.isfinite(logqw)
            kl -= (resp[:, live] * (new_log[live] - logqw[live])[None, :]).sum(1)
            logqw = new_log
        elif mixture_weight_mode != "fixed":
            raise ValueError("mixture_weight_mode must be 'global' or 'fixed'")
        Btot = bbar.sum(0)
        expected = float(np.sum(Btot * s)) - 0.5 * (float(np.sum(Btot * g)) - float(np.sum(bbar * hmat))
                                                   + float(ex2.sum()))
        obj = expected - float(kl.sum()) + weight_logprior
        dalpha = float(np.max(np.abs(alpha - old_alpha)))
        rel = abs(obj - trace[-1]["objective"]) / max(1.0, abs(obj)) if trace else np.inf
        trace.append({"objective": obj, "expected_loglik_ratio": expected, "kl": float(kl.sum()),
                      "weight_log_prior": weight_logprior, "alpha_delta": dalpha, "objective_relative_delta": rel})
        if dalpha < tol and rel < tol:
            converged = True
            break
    final_logbf = np.zeros(Lc)
    for ell in range(Lc):
        final_logbf[ell] = _single_effect(s - g + hmat[ell], H, comps, logpi, logqw)[2]
    nonnull = alpha * (1.0 - null_resp) if null_index is not None else alpha.copy()
    pip = 1.0 - np.prod(1.0 - nonnull, axis=0)
    coef = bbar.sum(0)
    if ld_r is None or ld_r2 is None:
        Rm = Xs.T @ Xs / n
        dd = np.sqrt(np.maximum(np.diag(Rm), 1e-300))
        Rm = Rm / dd[:, None] / dd[None, :]
        Rm[:, sd_raw <= 1e-8] = 0.0
        Rm[sd_raw <= 1e-8, :] = 0.0
        np.fill_diagonal(Rm, 1.0)
        R = Rm if ld_r is None else np.asarray(ld_r, float)
        R2 = Rm * Rm if ld_r2 is None else np.asarray(ld_r2, float)
    else:
        R, R2 = np.asarray(ld_r, float), np.asarray(ld_r2, float)
    R, R2 = np.nan_to_num(R), np.nan_to_num(R2)
    css, rows_cs, diag = [], [], []
    for ell in range(Lc):
        cs = credible_set_idx(alpha[ell], coverage)
        css.append(cs)
        tri = np.triu_indices(len(cs), 1)
        vr = np.abs(R[np.ix_(cs, cs)][tri]) if len(cs) > 1 else np.array([1.0])
        vr2 = R2[np.ix_(cs, cs)][tri] if len(cs) > 1 else np.array([1.0])
        nn = float(nonnull[ell].sum())
        purity = {"cs_min_abs_r": float(np.min(vr)), "cs_median_abs_r": float(np.median(vr)),
                  "cs_min_r2": float(np.min(vr2)), "cs_median_r2": float(np.median(vr2))}
        diag.append(dict(effect=ell + 1, conditional_logbf=float(final_logbf[ell]), cs_size=len(cs),
                         coverage=float(alpha[ell, cs].sum()), nonnull_mass=nn, **purity,
                         evidence_pass=bool(final_logbf[ell] >= cs_min_logbf),
                         purity_pass=bool(purity["cs_min_abs_r"] >= cs_min_abs_r),
                         nonnull_pass=bool(nn >= min_nonnull_mass)))
        for j in cs:
            rows_cs.append({"effect": ell + 1, "snp": snps[j], "alpha": float(alpha[ell, j]),
                            "coverage": float(alpha[ell, cs].sum()), "cs_size": len(cs), **purity})
    diagdf = pd.DataFrame(diag)
    diagdf["selected"] = diagdf.evidence_pass & diagdf.purity_pass & diagdf.nonnull_pass
    diagdf["global_null_pvalue"] = np.nan
    csdf = pd.DataFrame(rows_cs, columns=["effect", "snp", "alpha", "coverage", "cs_size", "cs_min_abs_r",
                                          "cs_median_abs_r", "cs_min_r2", "cs_median_r2"])
    selected = diagdf.loc[diagdf.selected, "effect"].to_numpy()
    eff_names = [f"effect{i + 1}" for i in range(Lc)]
    resp_df = pd.DataFrame(resp, index=eff_names, columns=family.names)
    out = {
        "pip": pd.DataFrame({"snp": snps, "pip": pip, "posterior_effect_l2": np.sqrt((coef ** 2).sum(1))})
        .sort_values("pip", ascending=False),
        "alpha": pd.DataFrame(alpha, index=eff_names, columns=snps),
        "alpha_nonnull": pd.DataFrame(nonnull, index=eff_names, columns=snps),
        "credible_sets": csdf, "credible_set_indices": css,
        "selected_credible_sets": csdf.loc[csdf.effect.isin(selected)].copy(),
        "selected_credible_set_indices": [css[i - 1] for i in selected],
        "component_diagnostics": diagdf, "component_logbf": final_logbf,
        "coef": pd.DataFrame(coef, index=snps, columns=tnames),
        "prior_covariances": dict(zip(family.names, family.covariances)),
        "prior_mixture_weights": pd.Series(np.exp(logqw) / np.exp(logqw).sum(), index=family.names),
        "prior_initial_weights": pd.Series(qw, index=family.names),
        "prior_responsibilities": resp_df.sum(0), "prior_responsibilities_by_effect": resp_df,
        "prior_weights": pd.Series(pi, index=snps), "ld_r": R, "ld_r2": R2,
        "objective_trace": trace, "converged": converged, "n_iter": it + 1,
        "selection_calibration": "uncalibrated_bf_purity_and_nonnull_screen",
        "likelihood": "observed", "precision": precision, "calibration": calibration,
        "residual_covariance": pd.DataFrame(Eu, index=tnames, columns=tnames),
        "complete_rows": rows, "n_used": int(rows.sum()),
        "n_complete": int(np.isfinite(Yr).all(axis=1).sum()),
        "n_used_per_trait": pd.Series(np.isfinite(Yr).sum(0), index=tnames),
        "x_mean": mu, "x_scale": sd, "snps": snps, "traits": tnames,
        "score": pd.DataFrame(s, index=snps, columns=tnames),
    }
    fac = sorted({f for f in family.factor if f is not None})
    if fac:
        fp = pd.DataFrame({f: resp_df.loc[:, [nm for nm, ff in zip(family.names, family.factor) if ff == f]].sum(1)
                           for f in fac})
        out["factor_posterior"] = fp
        if factor_loadings is not None:
            Lf = loadings_frame(factor_loadings, tnames)
            sol = np.linalg.lstsq(Lf.to_numpy(float), coef.T, rcond=None)[0]
            out["factor_effects"] = pd.DataFrame(sol.T, index=snps, columns=[str(c) for c in Lf.columns])
    return out
