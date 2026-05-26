# BRCA Revision Run

- patients: `826`
- label counts: `{'LumA': 431, 'LumB': 172, 'Basal': 149, 'Her2': 74}`
- DIABLO status: mixOmics is installed and DIABLO can be integrated.
- repeated CV protocol: `3 x 5-fold stratified CV`
- evaluated variants: `['ensemble_cross_attention_fusion', 'logistic', 'ensemble_gated_fusion', 'ensemble_diablo_guided_gated', 'gated_fusion', 'cross_attention_fusion', 'diablo_guided_gated', 'diablo']`

## Summary
- `ensemble_cross_attention_fusion`: accuracy `0.9072 +/- 0.0238`, macro F1 `0.8942 +/- 0.0269`, balanced accuracy `0.8976 +/- 0.0287`
- `logistic`: accuracy `0.8975 +/- 0.0241`, macro F1 `0.8894 +/- 0.0264`, balanced accuracy `0.8926 +/- 0.0269`
- `ensemble_gated_fusion`: accuracy `0.8987 +/- 0.0283`, macro F1 `0.8884 +/- 0.0298`, balanced accuracy `0.8938 +/- 0.0315`
- `ensemble_diablo_guided_gated`: accuracy `0.8951 +/- 0.0241`, macro F1 `0.8851 +/- 0.0279`, balanced accuracy `0.8866 +/- 0.0273`
- `gated_fusion`: accuracy `0.8910 +/- 0.0319`, macro F1 `0.8784 +/- 0.0307`, balanced accuracy `0.8901 +/- 0.0275`
- `cross_attention_fusion`: accuracy `0.8930 +/- 0.0248`, macro F1 `0.8777 +/- 0.0268`, balanced accuracy `0.8817 +/- 0.0270`
- `diablo_guided_gated`: accuracy `0.8495 +/- 0.0314`, macro F1 `0.8350 +/- 0.0301`, balanced accuracy `0.8382 +/- 0.0348`
- `diablo`: accuracy `0.7873 +/- 0.0291`, macro F1 `0.7520 +/- 0.0367`, balanced accuracy `0.7636 +/- 0.0336`

## Mean gate weights
- `cross_attention_fusion`: `{'rna': 0.38921737869580586, 'mirna': 0.32540971636772154, 'rppa': 0.28537287960449853}`
- `diablo_guided_gated`: `{'rna': 0.41736008127530416, 'mirna': 0.28069503208001456, 'rppa': 0.3019448459148407}`
- `gated_fusion`: `{'rna': 0.6614085217316945, 'mirna': 0.19797538071870804, 'rppa': 0.14061606427033743}`