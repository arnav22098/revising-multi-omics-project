# BRCA Revision Run

- patients: `826`
- label counts: `{'LumA': 431, 'LumB': 172, 'Basal': 149, 'Her2': 74}`
- DIABLO status: mixOmics is installed and DIABLO can be integrated.

## Summary
- `logistic`: accuracy `0.9019`, macro F1 `0.8947`, weighted F1 `0.9027`
- `ensemble`: accuracy `0.8946`, macro F1 `0.8838`, weighted F1 `0.8955`
- `deep_hybrid`: accuracy `0.8765`, macro F1 `0.8543`, weighted F1 `0.8769`
- `diablo`: accuracy `0.7894`, macro F1 `0.7573`, weighted F1 `0.7959`

## Mean gate weights
- `{'rna': 0.34119447469711306, 'mirna': 0.3438098907470703, 'rppa': 0.3149955928325653}`