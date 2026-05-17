# Revising Multi Omics Project

This repository is a fresh implementation track for BRCA subtype prediction on `TCGA-BRCA`, built to support both current multi-omics experiments and future multimodal expansion into imaging such as MRI.

## Current objective

- predict breast cancer subtypes (`Basal`, `Her2`, `LumA`, `LumB`)
- integrate `RNA`, `miRNA`, and `RPPA` now
- recover `methylation` from the full TCGA array when needed
- leave clean extension points for `CNV` and MRI/image encoders later

## What is implemented

- a reproducible TCGA-BRCA data loader and patient aligner
- cohort manifest and data-provenance artifacts for each run
- a strong logistic-regression benchmark
- a new deep multimodal architecture: `RevisingMultiOmicsNet`
- a real `DIABLO` benchmark path through `R/mixOmics`
- a raw-methylation recovery loader that derives a compact CpG block from the full TCGA methylation array
- a future-ready MRI encoder scaffold and multimodal fusion entry point

## Current status

The honest archived-label benchmark remains below the requested `95%` threshold in this environment. That is a data and label-path limitation, not something I am going to hide with a leaky setup.

The strongest reliable baseline observed so far on the archived BRCA subtype labels is still around:

- accuracy: about `0.90`
- macro F1: about `0.89`

The current repeated benchmark on `RNA + miRNA + RPPA` with `826` shared patients uses `3 x 5-fold stratified CV` and gives:

- `ensemble`: accuracy `0.9003 +/- 0.0233`, macro F1 `0.8917 +/- 0.0252`, balanced accuracy `0.8951 +/- 0.0264`
- `logistic`: accuracy `0.8975 +/- 0.0241`, macro F1 `0.8894 +/- 0.0264`, balanced accuracy `0.8926 +/- 0.0269`
- `deep_hybrid`: accuracy `0.8862 +/- 0.0249`, macro F1 `0.8684 +/- 0.0320`, balanced accuracy `0.8748 +/- 0.0381`
- `diablo`: accuracy `0.7873 +/- 0.0291`, macro F1 `0.7520 +/- 0.0367`, balanced accuracy `0.7636 +/- 0.0336`

The strongest ablation I found after enabling DIABLO was a smaller `RNA + RPPA` setup, where the ensemble reached accuracy `0.9048`, but the default 3-block logistic model still held the best macro F1.

## Layout

- `configs/brca_revision.yaml`
  Main experiment config.
- `experiments/run_brca_revision.py`
  End-to-end experiment entry point.
- `src/revising_multiomics/data/`
  TCGA loaders, raw methylation recovery, and patient alignment logic.
- `src/revising_multiomics/models/`
  Deep multimodal model and future imaging components.
- `src/revising_multiomics/training/`
  Training, preprocessing, and evaluation utilities.
- `src/revising_multiomics/diablo/`
  Optional `DIABLO` bridge and R script.
- `docs/future_extension.md`
  MRI and clinical-extension roadmap.
- `docs/implementation_plan.md`
  Architecture rationale and rollout plan for the revised model family.
- `results/brca_revision_run/data_provenance.md`
  Cohort-retention summary and exclusion reasons for the default run.

## Run

```powershell
python experiments/run_brca_revision.py --config configs/brca_revision.yaml
```

## Notes

- `mixOmics` is installed on the current machine, so the DIABLO benchmark path runs directly.
- the current tested path uses the archived subtype labels plus shared `RNA + miRNA + RPPA` patient overlap
- each run now writes `cohort_manifest.csv`, `cohort_summary.json`, `data_provenance.md`, fold-level predictions, class metrics, and confusion-matrix counts
- the raw methylation loader works and recovers a `598`-patient `RNA + miRNA + RPPA + methylation` cohort, but that richer overlap currently does not beat the simpler 3-block baseline
- future imaging support is scaffolded in code but not trained here because no MRI cohort is aligned locally yet
