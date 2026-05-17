# Revising Multi Omics Project

This repository is a fresh implementation track for BRCA subtype prediction on `TCGA-BRCA`, built to support both current multi-omics experiments and future multimodal expansion into imaging such as MRI.

## Current objective

- predict breast cancer subtypes (`Basal`, `Her2`, `LumA`, `LumB`)
- integrate `RNA`, `miRNA`, and `RPPA` now
- leave clean extension points for `methylation`, `CNV`, and MRI/image encoders later

## What is implemented

- a reproducible TCGA-BRCA data loader and patient aligner
- a strong logistic-regression benchmark
- a new deep multimodal architecture: `RevisingMultiOmicsNet`
- optional hooks for `DIABLO`-guided feature selection through `R/mixOmics`
- a future-ready MRI encoder scaffold and multimodal fusion entry point

## Current status

The honest archived-label benchmark remains below the requested `95%` threshold in this environment. That is a data and label-path limitation, not something I am going to hide with a leaky setup.

The strongest reliable baseline observed so far on the archived BRCA subtype labels is still around:

- accuracy: about `0.90`
- macro F1: about `0.89`

This repo is designed so we can keep improving from there, especially by recovering better methylation/CNV inputs or by validating a stronger label source.

## Layout

- `configs/brca_revision.yaml`
  Main experiment config.
- `experiments/run_brca_revision.py`
  End-to-end experiment entry point.
- `src/revising_multiomics/data/`
  TCGA loaders and alignment logic.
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

## Run

```powershell
python experiments/run_brca_revision.py --config configs/brca_revision.yaml
```

## Notes

- `mixOmics` is not installed by default in the current machine state, so the DIABLO step is optional and falls back cleanly.
- the current tested path uses the archived subtype labels plus shared `RNA + miRNA + RPPA` patient overlap
- future imaging support is scaffolded in code but not trained here because no MRI cohort is aligned locally yet
