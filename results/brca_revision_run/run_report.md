# BRCA Revision Run

- patients: `826`
- label counts: `{'LumA': 431, 'LumB': 172, 'Basal': 149, 'Her2': 74}`
- DIABLO status: mixOmics is installed and DIABLO can be integrated.
- repeated CV protocol: `3 x 5-fold stratified CV`

## Summary
- `ensemble`: accuracy `0.9003 +/- 0.0233`, macro F1 `0.8917 +/- 0.0252`, balanced accuracy `0.8951 +/- 0.0264`
- `logistic`: accuracy `0.8975 +/- 0.0241`, macro F1 `0.8894 +/- 0.0264`, balanced accuracy `0.8926 +/- 0.0269`
- `deep_hybrid`: accuracy `0.8862 +/- 0.0249`, macro F1 `0.8684 +/- 0.0320`, balanced accuracy `0.8748 +/- 0.0381`
- `diablo`: accuracy `0.7873 +/- 0.0291`, macro F1 `0.7520 +/- 0.0367`, balanced accuracy `0.7636 +/- 0.0336`

## Mean gate weights
- `{'rna': 0.3728429635365804, 'mirna': 0.31998973786830903, 'rppa': 0.3071672668059667}`