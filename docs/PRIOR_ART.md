# Prior art and differentiation

This note records the related work checked for PerturbationSplit, what
each work does and does not cover, and the narrow sense in which this
bench differs. It is based on the S0 prior-art gate (live web checks,
2026-12-20) and the T013 independent review's live recheck (2026-12-20).
Bibliographic details below are limited to what those two sources record;
details not present in them are omitted rather than reconstructed.

The six capabilities used for comparison are:

- **C1** — synthetic generator with known background factors, sparse
  perturbation effects, context interactions, confounding, and noise,
  saving truth components and support sets;
- **C2** — file-level oracle isolation: the predictor bundle contains no
  truth files;
- **C3** — model-agnostic audit of imported condition-mean predictions
  against known support truth (signal F1, invariant-gene FPR, BLR, delta
  RMSE, sign accuracy);
- **C4** — OOD split that separates additive (learnable) combinations
  from interaction-unidentifiable combinations;
- **C5** — controlled adversarial witnesses (baseline-only,
  background-leaky, sign-flip, OOD-fail) with failure flags;
- **C6** — fixed-seed calibration gate with frozen thresholds.

## Predictors (the objects this bench audits)

### PerturbedVAE — Jiang et al., ICML 2026

*What Makes a Representation Good for Single-Cell Perturbation
Prediction?* (ICML 2026 / PMLR 306; arXiv:2605.19343). This is the seed
paper for the project (seed S12). It argues that perturbation-invariant
information dominates expression data while perturbation-specific signal
is sparse, separates the two in its representation, and analyses
identifiability, including double-gene OOD settings.

Coverage: C1 partial (simulation experiments inside the paper, not a
reusable generator product); C3 absent (it is a predictor, not an auditor
of third-party predictions); C2/C4/C5/C6 absent. PerturbationSplit
borrows the problem framing — sparse signal easily masked by invariant
structure — and none of the model, representation-learning method, or
theory.

### GEARS

A graph-neural-network predictor for single-gene and multi-gene
perturbations (Nature Biotechnology 2023). GEARS is a prediction model:
it supplies combination-prediction capability (part of the setting C4
examines) but no truth decomposition, no oracle isolation, and no audit
of other models' predictions (C1/C2/C3/C5/C6 absent).
PerturbationSplit borrows the single/combination condition organization,
not the model or training code.

### CPA (Compositional Perturbation Autoencoder)

A compositional autoencoder that disentangles basal, perturbation, and
covariate effects and predicts combinations and dose responses. Like
GEARS, CPA is a predictor — an object this bench can audit — not an audit
tool. It covers none of C1/C2/C3/C5/C6; its combination prediction is
part of what C4-style evaluation examines.

## Real-data benchmarks

### scPerturBench

A benchmark of 27 methods on 29 real datasets with multiple metrics,
including OOD scenarios (Nature Methods 2026). It establishes that
empirical OOD benchmarking on real data already exists, and
PerturbationSplit makes no claim to be first at OOD benchmarking.

Coverage: C3 partial (overall and DEG-style metrics on real data, but
without a known support set there is no truth-defined signal F1,
invariant FPR, or BLR); C4 partial (empirical OOD scenarios, but no
additive truth identity and no unidentifiability marking); C1/C2/C5/C6
absent (no synthetic generator, no oracle-isolation contract, no
controlled adversarial witnesses, no fixed-seed calibration gate). Its
repository is GPL-3.0; no code or data from it is used here.

### Systema

A real-data evaluation framework (Nature Biotechnology 44(6):1050–1059,
2026; DOI 10.1038/s41587-025-02777-8) evaluated on 10 datasets. Systema
shows that standard metrics are inflated by systematic variation —
systematic differences between perturbed and control conditions — and
proposes a perturbed-centroid reference with centroid accuracy, alongside
perturbed-mean and matching-mean baselines. This is the closest prior
work in problem framing: background/systematic effects masking
perturbation learning is documented there, on real data, and
PerturbationSplit does not claim to have raised the issue first.

Coverage: C3 partial (delta Pearson and centroid accuracy on real data,
without generator support truth, so no truth-referenced F1/FPR/BLR); C5
partial (mean baselines that expose systematic effects, but not
controlled synthetic counterexamples with R²/F1 separation thresholds);
C1/C2/C4/C6 absent. The difference is the instrument: Systema corrects
metrics on real data where truth is unknown; PerturbationSplit
manufactures data where truth is known by construction, so support
recovery and leakage can be scored exactly.

### AmbiModBench

A specificity-aware benchmark (arXiv:2609.32527) showing that absolute
metrics cannot separate target-specific signal from shared background —
metrics stay high even under gene shuffling — and screening specificity
with a training-mean reference plus gene-coordinate permutation on
K562/RPE1/Norman real data.

Coverage: C3 partial (real-data specificity screening without known
support truth); C5 partial (permutation negative controls, not synthetic
controlled counterexamples); C1/C2/C4/C6 absent. As with Systema, the
problem is publicly established; the difference is the synthetic-truth
audit instrument.

### Baseline discipline (Ahlmann-Eltze et al.)

Work reported in the checked sources (Nature Methods 2025, via review
summaries) found deep models not beating mean baselines on unseen single
perturbations, and not beating additive baselines on combinations. This
is background evidence for why baseline-only and additive-composer
witnesses matter; it is not itself an audit tool and covers none of
C1–C6 as a product.

## Leakage-audit tools noted at T013

The T013 independent review's live recheck (2026-12-20) found two further
leakage-oriented works beyond the S0 gate: a leakage-aware split-audit
benchmark (Research Square, August 2026) and `biorigor`, a real-data
leakage auditor. Both audit real-data splits and contamination. Neither
provides the C1–C6 combination: no synthetic known-support generator, no
oracle-isolation bundle contract, no truth-referenced F1/FPR/BLR delta
audit, no additive vs interaction-unidentifiable split, no controlled
adversarial witnesses, and no fixed-seed calibration gate. They address
a neighbouring failure (train/test contamination in real datasets)
rather than background-expression fit masquerading as perturbation
recovery.

## Differentiation

Among the works checked, none combines all six capabilities C1–C6. The
closest works in framing (Systema, AmbiModBench) operate on real data,
where the true perturbation support is unknown, so they correct or screen
metrics rather than score exact support recovery. The closest works in
setting (GEARS, CPA, PerturbedVAE) are predictors. scPerturBench
benchmarks predictors empirically at scale. The leakage-audit tools
examine split contamination in real datasets.

PerturbationSplit's contribution is deliberately narrow: a
model-agnostic audit in which the generator holds the hidden support
truth, so perturbation-signal recovery (F1), background leakage (FPR,
BLR), direction (sign accuracy), and compositional generalization
(additive OOD r) are scored against exact truth; interaction
combinations that cannot be identified from training information are
labelled as such instead of scored as failures; controlled witnesses
prove each failure flag can fire; and a fixed-seed 1000-case gate
calibrates the whole instrument. It complements real-data benchmarks
rather than replacing them: it can falsify a predictor's signal-recovery
claim under controlled mechanisms, and it says nothing about real
biology (see [LIMITATIONS.md](LIMITATIONS.md)).

No "first", "only", or "novel" claim is made. The S0 gate's conclusion is
scoped to the sources checked: within them, no work covers C1–C6
jointly. Unchecked implementations may exist.

## References

1. Jiang et al. (2026). *What Makes a Representation Good for
   Single-Cell Perturbation Prediction?* ICML 2026 / PMLR 306.
   arXiv:2605.19343.
2. GEARS (2023). Nature Biotechnology.
   https://www.nature.com/articles/s41587-023-01905-6
3. CPA — Compositional Perturbation Autoencoder.
   https://github.com/theislab/CPA
4. scPerturBench (2026). *Benchmarking algorithms for generalizable
   single-cell perturbation response prediction.* Nature Methods.
   https://www.nature.com/articles/s41592-025-02980-0
5. Systema (2026). Nature Biotechnology 44(6):1050–1059.
   DOI 10.1038/s41587-025-02777-8.
   https://www.nature.com/articles/s41587-025-02777-8
6. AmbiModBench. arXiv:2609.32527.
7. Leakage-aware split-audit benchmark (Research Square, August 2026) —
   as recorded in the T013 independent review's live recheck; no DOI
   recorded in the checked sources.
8. biorigor (real-data leakage auditor) — as recorded in the T013
   independent review's live recheck; no version or DOI recorded in the
   checked sources.
