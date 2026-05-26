# Implementation Plan

## Model family

The revised project centers on a new hybrid model family:

- `RevisingMultiOmicsNet`
- `GatedFusionNet`
- `CrossAttentionFusionNet`
- `DIABLO`-guided gated fusion

It combines:

- modality-specific deep encoders
- gating to estimate per-modality contribution
- cross-attention over modality tokens
- optional future MRI/image branch

## Current supported modalities

- `RNA`
- `miRNA`
- `RPPA`
- optional recovered `methylation`

## Planned next modalities

- `methylation`
- `CNV`
- MRI or other imaging cohorts

## Why this design

This architecture is meant to separate three concerns:

1. robust tabular multi-omics learning now
2. future `DIABLO`-guided feature filtering
3. a clean route to joint omics + imaging fusion later

## Current tested pipeline

1. align patients across archived BRCA subtype labels and shared omics blocks
2. write a cohort manifest and provenance summary for the chosen modality set
3. build a strong classical baseline
4. train a deep multimodal fusion family
5. compare logistic, `DIABLO`, gated fusion, cross-attention fusion, `DIABLO`-guided fusion, and probability ensembles under repeated stratified CV
6. log modality gate weights, fold predictions, class metrics, and confusion counts for interpretation

## Future extension path

### DIABLO-guided learning

- use `mixOmics::block.splsda`
- generate subtype-aware compact omics blocks
- feed those selected blocks into the deep fusion model
- keep DIABLO fold-safe by fitting it only on each training split
- keep the `DIABLO` path only if it improves either macro-F1, balanced accuracy, or minority-class recall against raw-feature fusion

### MRI extension

- add paired MRI tensors
- encode imaging with `FutureMRIEncoder`
- fuse omics and imaging latents
- support missing-modality cases

### Clinical multi-task extension

- subtype prediction
- survival or recurrence prediction
- treatment-response prediction when labels exist
