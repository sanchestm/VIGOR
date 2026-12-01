"""Effect-prior families for multi-trait fine mapping, and their empirical-Bayes learning.

Every prior covariance is in *trait units* per standardized genotype:
``W = scale * D^{1/2} S D^{1/2}`` with ``D = diag(trait variance)`` and a shape
``S`` normalised so its largest diagonal entry is 1. ``scale`` is therefore the
largest per-trait fraction of phenotypic variance a 1-SD genotype change explains.

Shapes (families)
-----------------
singleton    one trait at a time (``e_k e_k'``), one component per trait.
E_shaped     residual correlation (formerly called ``iid``); phenotypic
             correlation when no G/E is supplied.
G            genetic correlation (supplied G).
factor       ``lambda_k lambda_k'`` for each stored FA/SFA loading column, keyed
             by the original factor name and orientation.
factor_mix   ``Lambda Lambda'`` (mixed factors).
specific     ``Psi`` (trait-specific genetic variances of the factor model).
independent  identity in standardized units (flexible off-factor fallback).
data_driven  full and rank-1 shapes from strong genome-wide z vectors
             (``prior_z``, mash-style); never the region's own statistics.
null         ``W = 0``: lets a single effect switch itself off.

Initial mixture weights are uniform over *families*, then over components inside
a family, so adding one singleton per trait does not dilute the other shapes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = ["PriorFamily", "build_prior_family", "pool_prior_weights", "loco_prior_weights",
           "calibrate_functional_priors", "loadings_frame", "trait_matrix", "resolve_covariance_fit"]


def loadings_frame(factor_loadings, trait_names):
    """Traits x factors loadings: DataFrames aligned by trait label, arrays by position (F1, F2, ...)."""
    names = [str(x) for x in trait_names]
    if isinstance(factor_loadings, pd.DataFrame):
        L = factor_loadings.copy()
        L.index = L.index.map(str)
        L.columns = [str(c) for c in L.columns]
        return L.reindex(names)
    A = np.asarray(factor_loadings, float)
    if A.ndim == 1:
        A = A[:, None]
    if A.shape[0] != len(names):
        raise ValueError("factor_loadings must have one row per trait")
    return pd.DataFrame(A, index=names, columns=[f"F{k + 1}" for k in range(A.shape[1])])


def resolve_covariance_fit(fit, trait_names):
    """G, E, genetic factor loadings and Psi from a covariance fit or decomposition.

    Accepts a :func:`vigor.genetic_varcov_PSD` result (Dataset or dict view; a
    native FA/SFA fit keeps its own ``'factor'`` loadings and ``'diag'`` Psi,
    used in their stored order and sign), a :func:`vigor.decompose_GE` result
    (``{'G': {'loadings', 'specific_var'}, 'G_reconstructed', ...}`` or its
    Dataset form with ``G_loadings``/``G_specific_var``). Everything is aligned to
    ``trait_names`` by trait label (unlabelled arrays must already follow them).

    Returns
    -------
    dict
        ``G``, ``E`` (DataFrames or None), ``factor_loadings`` (DataFrame,
        factors as columns, or None), ``factor_specific`` (Series or None),
        ``source`` (str).
    """
    from .multivariate import _result_view
    names = [str(x) for x in trait_names]
    if isinstance(fit, (pd.DataFrame, np.ndarray)):
        raise TypeError("covariance_fit must be a fit or decomposition; pass a matrix as G= or E=")
    view = _result_view(fit)
    if not hasattr(view, "get"):
        raise TypeError("covariance_fit must be a covariance-fit result or a decomposition")

    def positional(index, size):
        """Unlabelled (RangeIndex/integer) axes of the right length are read by position."""
        idx = pd.Index(index)
        return len(idx) == size and (isinstance(idx, pd.RangeIndex) or idx.dtype.kind in "iu") \
            and not set(map(str, idx)) & set(names)

    def labels_of(M):
        if not isinstance(M, pd.DataFrame) or positional(M.index, len(names)):
            return None
        return [str(x) for x in M.index]

    def frame(M, lbl):
        if M is None:
            return None
        if isinstance(M, dict) and len(M) and all(np.ndim(v) == 2 for v in M.values()):
            M = sum((v if isinstance(v, pd.DataFrame) else pd.DataFrame(np.asarray(v, float))) for v in M.values())
        if isinstance(M, pd.DataFrame) and positional(M.index, len(names)):
            M = M.to_numpy(float)
        if isinstance(M, pd.DataFrame):
            D = M.copy()
            D.index = D.index.map(str)
            D.columns = D.columns.map(str)
        else:
            A = np.asarray(M, float)
            if A.ndim != 2 or A.shape[0] != A.shape[1]:
                return None
            lab = lbl if lbl is not None and len(lbl) == len(A) else names
            if len(lab) != len(A):
                raise ValueError("unlabelled covariance does not match the number of traits")
            D = pd.DataFrame(A, index=lab, columns=lab)
        D = D.reindex(index=names, columns=names)
        if D.isna().any().any():
            raise ValueError("covariance_fit does not cover every fine-mapped trait")
        return D

    def is_matrix(M):
        return isinstance(M, pd.DataFrame) or (not isinstance(M, dict) and M is not None and np.ndim(M) == 2)

    Graw, Eraw = view.get("G"), view.get("E")
    decG = Graw if isinstance(Graw, dict) and "loadings" in Graw else None
    decE = Eraw if isinstance(Eraw, dict) and "loadings" in Eraw else None
    comps = view.get("G_components")
    if decG is not None:
        Gm, src = view.get("G_reconstructed", decG.get("reconstructed")), "decompose_GE"
    elif isinstance(comps, dict) and len(comps) > 1:
        Gm, src = comps, "genetic_varcov_PSD (summed genetic components)"
    elif is_matrix(Graw):
        Gm, src = Graw, "genetic_varcov_PSD"
    else:  # decompose_GE Dataset view: G/E attrs hold scalar fit fields
        Gm, src = view.get("G_reconstructed"), "decompose_GE"
    if decE is not None:
        Em = view.get("E_reconstructed", decE.get("reconstructed"))
    else:
        Em = Eraw if is_matrix(Eraw) else view.get("E_reconstructed")
    fit_lbl = labels_of(Gm) if isinstance(Gm, pd.DataFrame) else labels_of(Em) if isinstance(Em, pd.DataFrame) else None
    G = frame(Gm, fit_lbl)
    E = frame(Em, fit_lbl)
    if fit_lbl is None and G is not None:
        fit_lbl = names
    L, psi, fnames = None, None, None
    specs = view.get("component_specs") or {}
    spec = specs.get("genetic") if isinstance(specs, dict) else None
    if spec is None and isinstance(specs, dict) and len(specs) == 1:
        spec = next(iter(specs.values()))
    if spec is None:
        spec = view.get("G_spec")
    if isinstance(spec, dict) and spec.get("factor") is not None and np.ndim(spec.get("factor")) == 2:
        L = np.asarray(spec["factor"], float)
        psi = spec.get("diag")
        fnames = spec.get("factor_names")
        src += " + native factors"
    elif decG is not None:
        L, psi = decG.get("loadings"), decG.get("specific_var")
        src += " + FA loadings"
    elif view.get("G_loadings") is not None:
        L, psi = view.get("G_loadings"), view.get("G_specific_var")
        src += " + FA loadings"
    loadings = None
    specific = None
    if L is not None:
        if isinstance(L, pd.DataFrame) and positional(L.index, len(names)):
            Ld = pd.DataFrame(L.to_numpy(float), index=fit_lbl if fit_lbl is not None else names,
                              columns=[str(c) for c in L.columns])
        elif isinstance(L, pd.DataFrame):
            Ld = L.copy()
            Ld.index = Ld.index.map(str)
            Ld.columns = [str(c) for c in Ld.columns]
        else:
            A = np.asarray(L, float)
            lab = fit_lbl if fit_lbl is not None and len(fit_lbl) == len(A) else names
            cols = [str(c) for c in fnames] if fnames is not None and len(fnames) == A.shape[1] else \
                [f"F{k + 1}" for k in range(A.shape[1])]
            Ld = pd.DataFrame(A, index=lab, columns=cols)
        loadings = Ld.reindex(names)
        if loadings.isna().any().any():
            raise ValueError("factor loadings do not cover every fine-mapped trait")
        if psi is not None:
            ps = pd.Series(np.asarray(psi, float).ravel(),
                           index=Ld.index if len(np.ravel(psi)) == len(Ld) else names[:len(np.ravel(psi))])
            if isinstance(psi, pd.Series) and not positional(psi.index, len(names)):
                ps = psi.copy()
                ps.index = ps.index.map(str)
            specific = ps.reindex(names)
            if specific.isna().any():
                specific = None
    if G is None and E is None and loadings is None:
        raise ValueError("covariance_fit holds no G, E or genetic factor loadings")
    return {"G": G, "E": E, "factor_loadings": loadings, "factor_specific": specific, "source": src}


def trait_matrix(M, trait_names, name):
    """A t x t matrix; DataFrames are aligned to ``trait_names`` by label, arrays taken by position."""
    if M is None:
        return None
    names = [str(x) for x in trait_names]
    t = len(names)
    if isinstance(M, pd.DataFrame):
        D = M.copy()
        D.index = D.index.map(str)
        D.columns = D.columns.map(str)
        A = D.reindex(index=names, columns=names).to_numpy(float)
    else:
        A = np.asarray(M, float)
    if A.shape != (t, t) or not np.isfinite(A).all():
        raise ValueError(f"{name} must be a finite {t} x {t} matrix aligned to the traits")
    return 0.5 * (A + A.T)


@dataclass
class PriorFamily:
    """Prior covariance components in trait units.

    Attributes
    ----------
    covariances : list of (t, t) arrays
    names : list of str
        ``<shape>_<scale>`` (e.g. ``singleton:trait3_0.03``, ``factor:F2_0.1``, ``null``).
    family, shape, factor : list
        Family label, shape label and originating factor name (None otherwise).
    scales : list of float
        Scale of each component (0 for the null).
    init_weights : array
        Starting mixture weights (uniform over families).
    trait_names : list of str
    trait_variance : array
        Diagonal ``D`` used for trait units.
    """
    covariances: list
    names: list
    family: list
    shape: list
    factor: list
    scales: list
    init_weights: np.ndarray
    trait_names: list
    trait_variance: np.ndarray
    metadata: dict = field(default_factory=dict)

    def weights_series(self, w=None):
        return pd.Series(self.init_weights if w is None else np.asarray(w, float), index=self.names,
                         name="prior_mixture_weight")


def _corr_shape(C):
    C = 0.5 * (np.asarray(C, float) + np.asarray(C, float).T)
    w, V = np.linalg.eigh(C)
    C = (V * np.clip(w, 0.0, None)) @ V.T
    m = float(np.max(np.diag(C)))
    return C / m if m > 0 else None


def build_prior_family(trait_names, *, G=None, E=None, Y=None, trait_variance=None, factor_loadings=None,
                       factor_specific=None, prior_z=None, n_data_driven=3, scales=(.01, .03, .1, .3),
                       families=("singleton", "E_shaped", "G", "factor", "factor_mix", "specific", "independent",
                                 "data_driven"),
                       null_component=True, null_weight=None):
    """Build the prior mixture in trait units.

    Parameters
    ----------
    trait_names : sequence of str
    G, E : (t, t) arrays, optional
        Genome-wide genetic and residual covariances (trait units, null fit).
    Y : (n, t) array, optional
        Phenotypes (NaN allowed); gives trait variances and the phenotypic
        correlation used as ``E_shaped`` when E is absent.
    trait_variance : (t,) array, optional
        Overrides ``D``; default ``diag(G + E)`` or the observed variance of Y.
    factor_loadings : DataFrame (traits x factors), optional
        Original FA/SFA loadings with factor names as columns.
    factor_specific : Series or array (traits), optional
        Specific genetic variances ``Psi``.
    prior_z : (m, t) array or DataFrame, optional
        Strong genome-wide z vectors for data-driven shapes.
    families : sequence of str
        Shapes to include when their inputs exist.
    null_component : bool
        Include the ``W = 0`` component.
    null_weight : float, optional
        Initial weight of the null component (default: one family's share).
    """
    names_t = [str(x) for x in trait_names]
    t = len(names_t)
    sc = np.asarray(scales, float)
    if sc.ndim != 1 or not len(sc) or not np.isfinite(sc).all() or (sc <= 0).any():
        raise ValueError("prior_scales must be a nonempty positive finite sequence")

    G, E = trait_matrix(G, names_t, "G"), trait_matrix(E, names_t, "E")
    Ya = None if Y is None else np.asarray(Y, float).reshape(len(Y), -1)
    if trait_variance is not None:
        v = np.asarray(trait_variance, float)
    elif G is not None and E is not None:
        v = np.diag(G + E).copy()
    elif Ya is not None:
        v = np.nanvar(Ya, axis=0, ddof=1)
    else:
        v = np.ones(t)
    if v.shape != (t,) or not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("trait variances must be positive and finite")
    sd = np.sqrt(v)
    std = lambda C: C / sd[:, None] / sd[None, :]
    shapes = []  # (family, shape_name, S, factor)
    fam = set(families)
    if "singleton" in fam:
        for k, nm in enumerate(names_t):
            S = np.zeros((t, t))
            S[k, k] = 1.0
            shapes.append(("singleton", f"singleton:{nm}", S, None))
    if "E_shaped" in fam:
        if E is not None:
            S = _corr_shape(std(E))
        elif Ya is not None and t > 1:
            S = _corr_shape(pd.DataFrame(Ya).cov(min_periods=3).fillna(0.0).to_numpy() / sd[:, None] / sd[None, :])
        else:
            S = None
        if S is not None and t > 1:
            shapes.append(("E_shaped", "E_shaped", S, None))
    if "G" in fam and G is not None:
        S = _corr_shape(std(G))
        if S is not None:
            shapes.append(("G", "G", S, None))
    if factor_loadings is not None:
        Lf = loadings_frame(factor_loadings, names_t)
        if Lf.isna().any().any():
            raise ValueError("factor_loadings must cover every trait")
        Ls = Lf.to_numpy(float) / sd[:, None]
        if "factor" in fam:
            for j, fname in enumerate(map(str, Lf.columns)):
                S = _corr_shape(np.outer(Ls[:, j], Ls[:, j]))
                if S is not None:
                    shapes.append(("factor", f"factor:{fname}", S, fname))
        if "factor_mix" in fam and Ls.shape[1] > 1:
            S = _corr_shape(Ls @ Ls.T)
            if S is not None:
                shapes.append(("factor_mix", "factor_mix", S, None))
    if "specific" in fam and factor_specific is not None:
        psi = (pd.Series(factor_specific).reindex(names_t).to_numpy(float)
               if isinstance(factor_specific, (pd.Series, dict)) else np.asarray(factor_specific, float))
        if psi.shape != (t,) or not np.isfinite(psi).all() or (psi < 0).any():
            raise ValueError("factor_specific must be t nonnegative values")
        S = _corr_shape(np.diag(psi / v))
        if S is not None:
            shapes.append(("specific", "specific", S, None))
    if "independent" in fam and t > 1:
        shapes.append(("independent", "independent", np.eye(t), None))
    if "data_driven" in fam and prior_z is not None:
        Z = (prior_z.reindex(columns=names_t).to_numpy(float) if isinstance(prior_z, pd.DataFrame)
             else np.asarray(prior_z, float))
        if Z.ndim != 2 or Z.shape[1] != t:
            raise ValueError("prior_z must be strong-signal z vectors (rows) by trait")
        Z = Z[np.isfinite(Z).all(axis=1)]
        if len(Z) >= 2:
            C = Z.T @ Z / len(Z)  # z vectors live on standardized trait units
            S = _corr_shape(C)
            if S is not None:
                shapes.append(("data_driven", "data_driven:full", S, None))
            w, V = np.linalg.eigh(0.5 * (C + C.T))
            for k in range(min(int(n_data_driven), t)):
                vec = V[:, -(k + 1)]
                if w[-(k + 1)] > 1e-12:
                    shapes.append(("data_driven", f"data_driven:pc{k + 1}", _corr_shape(np.outer(vec, vec)), None))
    if not shapes:
        raise ValueError("no prior shape could be built; supply traits with variance or G/E")
    covs, names, family, shape, factor, scales_out = [], [], [], [], [], []
    for f_, nm, S, fac in shapes:
        W0 = S * sd[:, None] * sd[None, :]
        for s in sc:
            covs.append(float(s) * W0)
            names.append(f"{nm}_{float(s):g}")
            family.append(f_)
            shape.append(nm)
            factor.append(fac)
            scales_out.append(float(s))
    fams = list(dict.fromkeys(family))
    w = np.array([1.0 / (len(fams) * family.count(f_)) for f_ in family])
    if null_component:
        nw = (1.0 / (len(fams) + 1)) if null_weight is None else float(null_weight)
        if not 0 < nw < 1:
            raise ValueError("null_weight must lie in (0, 1)")
        w = np.r_[w * (1 - nw), nw]
        covs.append(np.zeros((t, t)))
        names.append("null")
        family.append("null")
        shape.append("null")
        factor.append(None)
        scales_out.append(0.0)
    return PriorFamily(covs, names, family, shape, factor, scales_out, w / w.sum(), names_t, v,
                       {"families": fams + (["null"] if null_component else []), "n_components": len(covs),
                        "units": "trait units per standardized genotype; scale = max per-trait variance fraction"})


def pool_prior_weights(fits, *, pseudocount=1.0, exclude_null=False):
    """Pool mixture responsibilities over many region fits into fixed prior weights.

    Each fit (return of :func:`vigor.multivariate.multitrait_bayes_finemap`)
    carries ``prior_responsibilities`` (expected number of effects per
    component). Weights = (sum of responsibilities + pseudocount * initial
    weights * n_components) normalised; pass them back as
    ``prior_mixture_weights`` with ``mixture_weight_mode='fixed'``.
    """
    tot = None
    init = None
    for f in fits:
        r = pd.Series(f["prior_responsibilities"], dtype=float)
        i0 = pd.Series(f.get("prior_initial_weights", pd.Series(1.0, index=r.index)), dtype=float)
        tot = r if tot is None else tot.add(r, fill_value=0.0)
        init = i0 if init is None else init.combine_first(i0)
    if tot is None:
        raise ValueError("no fits to pool")
    init = init.reindex(tot.index).fillna(init.mean())
    w = tot + float(pseudocount) * init / init.sum() * len(init)
    if exclude_null and "null" in w:
        w = w.drop("null")
    return (w / w.sum()).rename("prior_mixture_weight")


def loco_prior_weights(fits_by_chromosome, *, pseudocount=1.0):
    """Leave-one-chromosome-out pooled weights: chromosome -> weights from all others."""
    out = {}
    for c in fits_by_chromosome:
        others = [f for k, fs in fits_by_chromosome.items() if k != c for f in fs]
        if others:
            out[c] = pool_prior_weights(others, pseudocount=pseudocount)
    return out


def calibrate_functional_priors(annotations, fits, snp_chromosome, *, alpha=1e-4, max_iter=300):
    """Learn SNP prior weights from functional annotations on held-out chromosomes.

    A log-linear model ``E[PIP_j] = exp(b0 + w . a_j)`` is fitted (Poisson
    quasi-likelihood; sklearn's L2 penalty ``alpha/2 |w|^2`` is added to the *mean*
    deviance, so keep ``alpha`` small, default 1e-4) to the PIPs of fitted regions on
    all *other* chromosomes, then applied to each chromosome, so a region's own
    PIPs never set its own prior. Only independent evidence belongs here
    (validated coding consequence, regulatory annotation, eQTL/sQTL links), not
    positional gene overlap or LD-group size.

    Parameters
    ----------
    annotations : DataFrame
        SNP x feature matrix (numeric/boolean), indexed by SNP.
    fits : sequence of dict
        Fine-mapping results with ``pip`` (DataFrame with ``snp``, ``pip``).
    snp_chromosome : Series
        SNP -> chromosome for every annotated SNP.

    Returns
    -------
    dict
        ``prior_weights`` (Series over SNPs, mean 1, pass as ``prior_weights``),
        ``coefficients`` (DataFrame chromosome x feature) and
        ``heldout_enrichment`` (Series per chromosome: mean held-out PIP in the
        top prior decile divided by the mean held-out PIP).
    """
    from sklearn.linear_model import PoissonRegressor
    A = pd.DataFrame(annotations).astype(float)
    A.index = A.index.map(str)
    chrom = pd.Series(snp_chromosome).astype(str)
    chrom.index = chrom.index.map(str)
    pip = pd.concat([f["pip"].set_index("snp").pip.astype(float) for f in fits])
    pip.index = pip.index.map(str)
    pip = pip.groupby(level=0).max()
    snps = A.index.intersection(pip.index).intersection(chrom.index)
    if len(snps) < 10:
        raise ValueError("too few annotated SNPs with fitted PIPs")
    weights = pd.Series(1.0, index=A.index)
    coefs, enrich = {}, {}
    for c in sorted(chrom.reindex(A.index).dropna().unique()):
        train = snps[chrom.reindex(snps).to_numpy() != c]
        test = A.index[chrom.reindex(A.index).to_numpy() == c]
        if len(train) < 10 or not len(test):
            continue
        model = PoissonRegressor(alpha=float(alpha), max_iter=int(max_iter)).fit(A.loc[train], pip.loc[train])
        coefs[c] = pd.Series(model.coef_, index=A.columns)
        w = np.exp(A.loc[test].to_numpy() @ model.coef_)
        weights.loc[test] = w / np.mean(w)
        held = snps[chrom.reindex(snps).to_numpy() == c]
        if len(held) >= 10:
            top = weights.loc[held] >= weights.loc[held].quantile(.9)
            base = float(pip.loc[held].mean())
            enrich[c] = float(pip.loc[held][top].mean() / base) if base > 0 else np.nan
    return {"prior_weights": weights.rename("prior_weight"), "coefficients": pd.DataFrame(coefs).T,
            "heldout_enrichment": pd.Series(enrich, name="heldout_enrichment", dtype=float)}
