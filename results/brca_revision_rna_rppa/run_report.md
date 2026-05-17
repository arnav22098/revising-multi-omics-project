# BRCA Revision Run

- patients: `840`
- label counts: `{'LumA': 433, 'LumB': 177, 'Basal': 155, 'Her2': 75}`
- DIABLO status: mixOmics is installed and DIABLO can be integrated.
- repeated CV protocol: `3 x 5-fold stratified CV`

## Summary
- `ensemble`: accuracy `0.8988 +/- 0.0201`, macro F1 `0.8879 +/- 0.0198`, balanced accuracy `0.8906 +/- 0.0200`
- `logistic`: accuracy `0.8933 +/- 0.0207`, macro F1 `0.8839 +/- 0.0216`, balanced accuracy `0.8856 +/- 0.0201`
- `deep_hybrid`: accuracy `0.8944 +/- 0.0220`, macro F1 `0.8791 +/- 0.0247`, balanced accuracy `0.8799 +/- 0.0221`
- `diablo`: accuracy `0.7702 +/- 0.0313`, macro F1 `0.7545 +/- 0.0282`, balanced accuracy `0.7686 +/- 0.0311`

## Mean gate weights
- `{'rna': 0.5116449475288392, 'rppa': 0.48835506439208987}`