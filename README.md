# VIGOR

**Scalable multivariate genetic covariance, breeding-value prediction and genetic factor analysis.**

VIGOR estimates genetic (G) and residual (E) covariance across many traits from a
relationship kernel (GRM), predicts breeding values and missing phenotypes, scans
genotypes for effects on traits and latent genetic factors, and links loci to traits,
genes and networks. It is built for large animal panels with patchy phenotyping:
hundreds of traits measured on different subsets of thousands of animals.

Version 2.12.1 · Python ≥ 3.11 · MIT licence · development status: beta.

## Installation

Install the latest version straight from GitHub:

```bash
pip install "git+https://github.com/sanchestm/VIGOR"
```

With the optional components most analyses use (hyperparameter search, Zarr/Parquet
I/O, notebook progress bars and plotting):

```bash
pip install "VIGOR[hpo,io,progress,plot] @ git+https://github.com/sanchestm/VIGOR"
```

To pin a commit or tag (recommended for a paper or a long-running project), append it
after `@`:

```bash
pip install "VIGOR[hpo,io,progress,plot] @ git+https://github.com/sanchestm/VIGOR@<commit-or-tag>"
```

To upgrade an existing install to the latest commit:

```bash
pip install --upgrade --force-reinstall --no-deps "git+https://github.com/sanchestm/VIGOR"
```

For development, clone and install in editable mode:

```bash
git clone https://github.com/sanchestm/VIGOR.git
```

```bash
pip install -e "./VIGOR[test,hpo,io,progress,plot]"
```

A conda environment with the scientific stack and VIGOR from GitHub:

```bash
conda env create -f environment.yml
```

| Extra | Adds |
|---|---|
| `hpo` | Optuna, for `hyper_opt=True` covariance search |
| `io` | Zarr/Parquet/PLINK2/VCF readers and writers |
| `progress` | notebook progress displays (fastprogress) |
| `plot` | hvPlot / HoloViews / Bokeh / Datashader plotting |
| `scale` | Numba kernels for very large panels |
| `ml` | LightGBM, SHAP and UMAP for the nonlinear prediction experts |
| `network` | PCSF network prioritisation |
| `test` | pytest, ruff, build and notebook execution tools |
| `cuda` | CuPy (optional GPU kernels; the exact score pipeline stays on CPU) |

## Quick start

`Y` is an animals × traits `DataFrame` (NaN = not measured) and `K` a GRM labelled by
animal ID (a `DataFrame`, or a dict of named kernels for A/D/G×E models).

```python
import vigor

fit = vigor.genetic_varcov_PSD(K, Y, rank_G='full', rank_E='full', solver='lbfgs',
                               shrink_E='auto', progress=True)
pred = vigor.mvPredict(Y, K, fit)                    # breeding values / missing phenotypes
scores = vigor.organize_scores(Y, fit)
h2 = scores['heritability_table'].to_pandas()        # h2 per trait
rg = vigor.as_frame(scores['g_corr_table'])          # genetic and residual correlations
```

Results are labelled `xarray.Dataset`s: matrices and vectors are variables, settings
and diagnostics are attributes (`fit['G'].to_pandas()`, `fit.attrs[...]`).
`vigor.as_frame(...)` and `vigor.result_table(...)` give tidy tables, and `save_path=`
writes a result as Zarr.

### Standard errors and the h² prior

```python
fit = vigor.genetic_varcov_PSD(
    K, Y, rank_G='full', rank_E='full', solver='lbfgs',
    analytic_se='final', analytic_se_probes=64,
    analytic_kernel_factor='grm2us', spectral_se_kernel_rank=512,   # low-rank kernel for SEs
    h2_prior_strength=1.0, h2_prior_groups=None,                     # empirical-Bayes h2 prior
    progress=True)
vigor.organize_scores(Y, fit)['heritability_table'].to_pandas()   # h2, h2_se, h2_ci_low / h2_ci_high
```

The h² prior shrinks noisy heritabilities toward their group mean inside the fit;
its intervals target average coverage across a group of traits.

### Sparse factor analysis

```python
fit = vigor.genetic_varcov_PSD(
    K, Y, rank_G=150, rank_E=150, solver='lbfgs',
    factor_structure_G='sparse_fa', factor_structure_E='sparse_fa',
    factor_rotation_G='varimax', factor_rotation_E='varimax',
    factor_lambda_G='auto', factor_lambda_E='auto', factor_relaxed_refit=True)

from vigor.phenome import native_factor_loadings
loadings = native_factor_loadings(fit, 'G')   # traits x factors, exact zeros outside the support
```

Sparse FA uses an adaptive lasso on the loadings followed by an unpenalised refit on
the selected support. It gives interpretable factors; dense FA (or no factor
structure) is usually better for prediction and for reported genetic correlations.

### Residual shrinkage for prediction

`shrink_E` controls how residual correlations are shrunk before mvBLUP:

| Value | Policy |
|---|---|
| `'auto'` | per-pair overlap/(overlap+400) (the GDEC 3.1.3 policy); `'auto@s'` sets the strength |
| `'eb'`, `'fisher_eb_full'` | Fisher-z empirical Bayes |
| `'model_eb'`, `'model_eb@c'` | model-based per-pair EB from the fit's own precision |
| `'linear_analytic'` | closed-form Schäfer–Strimmer linear shrinkage |
| a number in [0, 1] | one global off-diagonal retention |

### Covariance hyperparameter search

```python
fit = vigor.genetic_varcov_PSD(
    K, Y, solver='lbfgs', hyper_opt=True,
    hyper_opt_kwargs={
        'n_trials': 60, 'checkpoint_dir': 'hpo_run', 'resume': True,
        'cv': {'trait_projects': projects, 'inner_folds': 2,
               'designs': ['unseen_animal', 'partial_cell']},
        'n_jobs': 2,
        'fit_screen': {'maxiter': 2000, 'factor_sparse_maxiter': 120},
        'fit_verify': {'maxiter': 20000, 'factor_sparse_maxiter': 2000},
    })
fit.attrs['hpo_status'], fit.attrs['hpo_selected_params']
```

The search tunes ranks, ridges, the sparse penalty and the h² prior by held-out
genetic prediction. It picks residual shrinkage per candidate from a cheap inner
grid and supports pruning, warm starts, time limits and resume. Use
`vigor.predict_hyperopt` for the selected deployment view and
`vigor.resume_hyperopt` to recover an interrupted run.

### Multivariate GWAS

```python
gwas = vigor.mvGWAS('genotypes/genotypes', Y, model='add-dom')   # LOCO score test, fast engine
```

The default `engine='fast'` uses the same inputs and output schema as the exact engine:
- **Score.** X'Py is exact for every variant.
- **Information.** D'PD is approximated: a ratio-calibrated genotype sum of squares on each
  trait's observed animals, times a pooled trait correlation. It is fitted per chromosome
  against exact information on `fast_calibration_variants=32` spread variants.
- **Diagnostics.** In-sample agreement is in `attrs['scan_group_metadata']`.
- **Cost.** One matrix product per block, with no covariance solve per variant even with
  missing phenotypes.

`engine='exact'` evaluates D'PD for every variant. With complete phenotypes and one kernel
it diagonalises V once per LOCO kernel. With missing cells it uses block PCG, which costs
seconds per variant for many traits.

The projected discovery scan (`engine='fast'` with `state=`) scans one GEMM per block against
the projected dual of an exact null. It is calibrated with simulated null traits, so real
signal cannot deflate it:

```python
from vigor import mvgwas_fast
null = vigor.prepare_score_null(Y, K_loco, G, E)        # one per chromosome (LOCO kernel)
state = mvgwas_fast.state_from_vigor_null(null, rank=10)
scan = vigor.mvGWAS('genotypes/genotypes', engine='fast', state={'12': state}, chromosomes=['12'])
scan.top_variants
```

### Factor GWAS

Test variants against the genetic factors of a fitted model, with
leave-one-chromosome-out backgrounds:

```python
gwas = vigor.factorGWAS(
    traits=Y, genotypes='genotypes/genotypes',      # PLINK 1 prefix
    component='G', decomposition=fit, factors=20,   # test the fitted factors themselves
    factor_method='native', background='loco',
    out='factor_gwas.zarr')
```

How the default `method='grammar_gamma'` works:
- **Scores.** Factor scores are exact: they come from the LOCO mvBLUP dual, and missing
  cells are handled.
- **Information.** It is x'x·S. The r×r matrix S is calibrated in factor space per
  chromosome from `null_reps=4` simulated null trait sets, solved with the same mvBLUP plan
  and scored in the same GEMM as the real data, so S uses every variant and no exact
  information model is built. A held-out replicate gives `null_lambda` in
  `attrs['scan_group_metadata']`.
- **Hits.** Exact rescoring is opt-in: variants passing `rescore_p` (default None) are
  rescored with the exact engine and flagged in `exact_rescored`.
- **LOCO kernels.** Built from one genome-wide pass; each chromosome then subtracts only its
  own variants.
- **Covariance.** G, E and the axes are estimated once, or taken from `decomposition`,
  rather than refitted per chromosome.

Other modes:
- `method='exact'` scores every variant with the exact engine.
- `loco_factor='refit'` re-estimates covariance and factors per chromosome group.

### Fine mapping and gene networks

```python
fm = vigor.fine_map_region(X, Y, methods=('bayes',), L=4,
                           gtf_path='genes.gtf.gz', gtf_variant_metadata=bim,   # chrom, pos, A1, A2
                           annotation_assembly='GRCr8', variant_assembly='GRCr8',
                           pcsf_export=True, pcsf_genotype_dosage_allele='A2')
fm.metadata['gene_scores'], fm.metadata['pcsf_inputs']['variant_nodes']
```

- **Observed-data likelihood.** `likelihood='observed'` (chosen automatically whenever
  complete-case deletion would drop animals, or when `kinship`/`covariates` are given) fits
  every animal with at least one trait through the GLS likelihood of the multivariate GWAS null.
  - It handles missing cells, covariates and, optionally, the LOCO `kinship` GRM
    (`gls='approx'` by default, or `'exact'`); G and E stay fixed at the genome-wide fit.
  - IBSS runs on the sufficient statistics s = D'Py and H_jj = D_j'PD_j, with matrix-free
    residual updates.
  - The complete-case path warns when it drops more than `max_drop_fraction` of the animals.
- **Priors.** They are in trait units (scale = fraction of trait variance per standardized
  genotype):
  - per-trait singletons, E-shaped, G;
  - one component per stored FA/SFA factor (`factor_loadings`, which keep their names and
    orientation), mixed factors, Ψ (`factor_specific`);
  - an independent fallback, data-driven shapes from genome-wide `prior_z`, and a null
    component.
- **Prior weights.** Mixture weights are learned by EM. `pool_prior_weights` and
  `loco_prior_weights` pool them across regions, and `calibrate_functional_priors` learns SNP
  priors from independent annotations on held-out chromosomes.
- **Factor outputs.** Fits report `factor_posterior` and `factor_effects`.
- **`fine_map_region` defaults use every ingredient and every phenotyped animal.**
  - `covariance_fit` (a `genetic_varcov_PSD` fit or a `decompose_GE` result) supplies G, E, the
    stored FA/SFA loadings and Ψ.
  - `kinship` (LOCO GRM) and `covariates` enter the Bayesian GLS likelihood.
  - HDBSCAN LD groups set an equal-group prior and give `bayes_group_pip`.
  - `haplotype_graph` adds radix-DAG haplotype nodes as joint candidates (`haplotype_pip`).
  - The auxiliary rankers (ridge, elastic net, sparse group, LightGBM) use observed-data
    versions (`vigor.finemap_rankers`) whenever a cell is missing or kinship/covariates are
    given (`auxiliary_likelihood='auto'`). They fit the same GLS loss on observed cells, so
    no phenotype is imputed. With kinship they use the fast LOCO-BLUP 'approx' operator.
    LightGBM is fitted per trait on the animals that observe it.
  - The result reports `n_used`/`n_complete`, and the wrapper reports `n_used_samples`.
- **Residual covariance (complete case).** The full trait residual covariance is estimated with
  light shrinkage toward the null diagonal (`residual_covariance='fit'`).
- **Credible sets.** Raw sets are kept. `selected_credible_sets` adds a screen (log BF ≥ log 10
  and min |r| ≥ 0.5); it is not a calibrated test unless `null_permutations` is set.
- **GTF priors.** Optional CDS/exon/gene-body prior weights and per-gene PIP summaries.
  Gene scores are rankings, not causal-gene probabilities, and assemblies must match.
- **PCSF export.** By default each credible set becomes one locus node.
  - Its prize is the component log BF and its circuit source is P(real).
  - Each candidate gene is linked with cost −log P(gene | locus), from α-weighted SNP links
    (GTF overlaps plus any `pcsf_additional_links`).
  - `pcsf_node_level='variant'` keeps one terminal per SNP. Betas are reported per counted allele.
- **PCSF.**
  - Prizes stay zero when they are zero. The default `'cap'` only winsorises positive prizes;
    `'logbf'`/`'logodds'` give β·max(0, x − τ) in log-odds units.
  - A virtual root (`omega`) yields a forest whose tree count is set by the data.
  - `degree_penalty` adds γ·½(log d_u + log d_v) to edge costs.
  - `edge_costs_from_evidence` combines typed evidence by noisy-OR, with cost = −log confidence.
  - Duplicate or reversed edges are no longer summed.
  - The rewire null keeps edge costs, and `pcsf_stability` perturbs prizes and edges without
    creating terminals.
- **Grounded circuit** (`vigor.grounded_circuit`).
  - Locus signal spreads over the gene network as an absorbing random walk.
  - Genes absorb credit per visit (`q0`). Background and hub leaks dissipate signal without
    credit, and known genes can be collection sinks.
  - Outputs: per-locus budget, transfer matrix, convergence score, through-current, and
    pairwise locus currents (`locus_pair_current`).
  - Calibration: `circuit_null` (genome-aware locus permutation or conductance-preserving rewire).
  - Modules: `extract_circuit_modules`, an HDBSCAN-style superlevel filtration requiring
    ≥ 2 independent loci.
  - Sparse forest with the same weights: `pcsf_from_circuit`.
  - LOCO tuning: `tune_circuit` and `tune_pcsf_readout` (Optuna TPE when `VIGOR[hpo]` is
    installed).

## Examples

| Folder | What it shows |
|---|---|
| [`examples/tutorials/`](examples/tutorials/README.md) | 17 topic notebooks (00–16): data model and storage, chromosome GRMs and LOCO, G/E/A/D/G×E covariance, factor decomposition, mvBLUP, prediction experts, multivariate GWAS on Zarr, effective tests, fine mapping with LD-aware SHAP, mediation, networks, haplotype GWAS, pedigree kinship, bootstrap uncertainty, end-to-end runs |
| `examples/tutorials/synthetic/` | the same topics on simulated data (run anywhere, no inputs needed); genotypes are written once to a reusable 2-bit packed Zarr store (`vigor.simulate_packed_cohort`) and streamed from it |
| `examples/tutorials/real_hs/` | the same topics on your own project; copy [`examples/project_config.py`](examples/project_config.py) into `<project>/vigor_run/` and edit the paths |
| [`examples/real26/`](examples/real26/MIGRATION.md) | full-cohort benchmark entrypoints (need a private 7,616-animal × 26-trait fixture) |
| [`examples/quickstart.py`](examples/quickstart.py) | simulate a small PLINK dataset and run VIGOR end to end |
| [`examples/compound_hyperopt.py`](examples/compound_hyperopt.py) | command-line `hyper_opt` run on your own kernel (`.npy`) and trait CSV |
| [`comparators/`](comparators/README.md) | GDEC 3.1.3 and the rrBLUP/BGLR R driver used as benchmarks |

The notebooks were checked against the 2.12.1 API but their outputs are cleared and
they were not re-executed for this release.

## Documentation

Every public function has a NumPy-style docstring covering its estimand, inputs,
outputs and cost, for example `help(vigor.genetic_varcov_PSD)`,
`help(vigor.factorGWAS)` or `help(vigor.mvGWAS)`.

## Command line

Installing VIGOR adds the `vigor` and `vigor-blup` commands (`vigor --help`).

## Issues

Please report bugs and questions at <https://github.com/sanchestm/VIGOR/issues>.
