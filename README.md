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
- a multi-variant deep fusion family with gated, cross-attention, and `DIABLO`-guided paths
- a real `DIABLO` benchmark path through `R/mixOmics`
- a raw-methylation recovery loader that derives a compact CpG block from the full TCGA methylation array
- a future-ready MRI encoder scaffold and multimodal fusion entry point

## Current status

The honest archived-label benchmark remains below the requested `95%` threshold in this environment. That is a data and label-path limitation, not something I am going to hide with a leaky setup.

The current repeated benchmark on `RNA + miRNA + RPPA` with `826` shared patients uses `3 x 5-fold stratified CV` and gives:

- `ensemble_cross_attention_fusion`: accuracy `0.9072 +/- 0.0238`, macro F1 `0.8942 +/- 0.0269`, balanced accuracy `0.8976 +/- 0.0287`
- `logistic`: accuracy `0.8975 +/- 0.0241`, macro F1 `0.8894 +/- 0.0264`, balanced accuracy `0.8926 +/- 0.0269`
- `ensemble_gated_fusion`: accuracy `0.8987 +/- 0.0283`, macro F1 `0.8884 +/- 0.0298`, balanced accuracy `0.8938 +/- 0.0315`
- `cross_attention_fusion`: accuracy `0.8930 +/- 0.0248`, macro F1 `0.8777 +/- 0.0268`, balanced accuracy `0.8817 +/- 0.0270`
- `gated_fusion`: accuracy `0.8910 +/- 0.0319`, macro F1 `0.8784 +/- 0.0307`, balanced accuracy `0.8901 +/- 0.0275`
- `diablo_guided_gated`: accuracy `0.8495 +/- 0.0314`, macro F1 `0.8350 +/- 0.0301`, balanced accuracy `0.8382 +/- 0.0348`
- `diablo`: accuracy `0.7873 +/- 0.0291`, macro F1 `0.7520 +/- 0.0367`, balanced accuracy `0.7636 +/- 0.0336`

The current best-performing approach is the `logistic + cross_attention_fusion` ensemble. The `DIABLO`-guided deep path is now implemented and benchmarked, but on this archived label path it does not yet beat the simpler raw-feature fusion family.

On the smaller `RNA + RPPA` ablation, the best result shifts slightly: the `logistic + diablo_guided_gated` ensemble reaches accuracy `0.9000 +/- 0.0211` and macro F1 `0.8915 +/- 0.0218`, suggesting that `DIABLO` guidance may help more once the modality set is narrower and cleaner.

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
- the strongest model family so far uses raw filtered omics with cross-attention fusion, then ensembles that prediction with logistic regression
- the raw methylation loader works and recovers a `598`-patient `RNA + miRNA + RPPA + methylation` cohort, but that richer overlap currently does not beat the simpler 3-block baseline
- future imaging support is scaffolded in code but not trained here because no MRI cohort is aligned locally yet
