# Future Extension Plan

## Near term

- recover a usable `methylation` matrix with patient alignment
- add `CNV` from a verified source rather than the incomplete archived pointer files
- validate whether `DIABLO`-guided feature selection beats plain supervised ANOVA filtering
- keep the simpler `RNA + miRNA + RPPA` baseline as the honest reference point while richer modalities are added

## Imaging extension

The deep model already includes a future `MRIEncoder`. Once a paired imaging dataset exists, the plan is:

1. preprocess MRI volumes or slices into a consistent tensor format
2. encode imaging with a CNN or vision-transformer branch
3. project imaging embeddings into the same latent space as omics
4. fuse image and omics tokens with attention
5. support:
   - omics only
   - MRI only
   - omics + MRI

## Research direction

- add survival or recurrence heads for multi-task learning
- test missing-modality robustness
- compare subtype performance across:
  - omics-only
  - imaging-only
  - hybrid omics + imaging
