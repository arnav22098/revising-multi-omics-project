# Implementation Plan

## Model family

The revised project centers on a new hybrid model family:

- `RevisingMultiOmicsNet`

It combines:

- modality-specific deep encoders
- attention over modality tokens
- gating to estimate per-modality contribution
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
2. build a strong classical baseline
3. train a deep multimodal fusion network
4. compare baseline, deep model, `DIABLO`, and probability ensemble
5. log modality gate weights for interpretation

## Future extension path

### DIABLO-guided learning

- use `mixOmics::block.splsda`
- generate subtype-aware compact omics blocks
- feed those selected blocks into the deep fusion model
- keep DIABLO fold-safe by fitting it only on each training split

### MRI extension

- add paired MRI tensors
- encode imaging with `FutureMRIEncoder`
- fuse omics and imaging latents
- support missing-modality cases

### Clinical multi-task extension

- subtype prediction
- survival or recurrence prediction
- treatment-response prediction when labels exist
