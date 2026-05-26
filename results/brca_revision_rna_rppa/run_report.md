# BRCA Revision Run

- patients: `840`
- label counts: `{'LumA': 433, 'LumB': 177, 'Basal': 155, 'Her2': 75}`
- DIABLO status: mixOmics is installed and DIABLO can be integrated.
- repeated CV protocol: `3 x 5-fold stratified CV`
- evaluated variants: `['ensemble_diablo_guided_gated', 'ensemble_gated_fusion', 'ensemble_cross_attention_fusion', 'logistic', 'cross_attention_fusion', 'gated_fusion', 'diablo_guided_gated', 'diablo']`

## Summary
- `ensemble_diablo_guided_gated`: accuracy `0.9000 +/- 0.0211`, macro F1 `0.8915 +/- 0.0218`, balanced accuracy `0.8948 +/- 0.0160`
- `ensemble_gated_fusion`: accuracy `0.8996 +/- 0.0195`, macro F1 `0.8889 +/- 0.0193`, balanced accuracy `0.8961 +/- 0.0190`
- `ensemble_cross_attention_fusion`: accuracy `0.8992 +/- 0.0186`, macro F1 `0.8870 +/- 0.0200`, balanced accuracy `0.8905 +/- 0.0164`
- `logistic`: accuracy `0.8933 +/- 0.0207`, macro F1 `0.8839 +/- 0.0216`, balanced accuracy `0.8856 +/- 0.0201`
- `cross_attention_fusion`: accuracy `0.8893 +/- 0.0286`, macro F1 `0.8739 +/- 0.0366`, balanced accuracy `0.8806 +/- 0.0334`
- `gated_fusion`: accuracy `0.8897 +/- 0.0225`, macro F1 `0.8738 +/- 0.0293`, balanced accuracy `0.8871 +/- 0.0331`
- `diablo_guided_gated`: accuracy `0.8377 +/- 0.0352`, macro F1 `0.8294 +/- 0.0358`, balanced accuracy `0.8395 +/- 0.0337`
- `diablo`: accuracy `0.7702 +/- 0.0313`, macro F1 `0.7545 +/- 0.0282`, balanced accuracy `0.7686 +/- 0.0311`

## Mean gate weights
- `cross_attention_fusion`: `{'rna': 0.5236614604791006, 'rppa': 0.47633854746818544}`
- `diablo_guided_gated`: `{'rna': 0.5784098505973816, 'rppa': 0.4215901573499044}`
- `gated_fusion`: `{'rna': 0.7557915369669597, 'rppa': 0.24420849879582723}`