# BRCA Revision Run

- patients: `840`
- label counts: `{'LumA': 433, 'LumB': 177, 'Basal': 155, 'Her2': 75}`
- DIABLO status: mixOmics is installed and DIABLO can be integrated.

## Summary
- `ensemble`: accuracy `0.9048`, macro F1 `0.8939`, weighted F1 `0.9055`
- `logistic`: accuracy `0.8905`, macro F1 `0.8823`, weighted F1 `0.8908`
- `deep_hybrid`: accuracy `0.8940`, macro F1 `0.8811`, weighted F1 `0.8948`
- `diablo`: accuracy `0.7667`, macro F1 `0.7521`, weighted F1 `0.7752`

## Mean gate weights
- `{'rna': 0.5302529215812684, 'rppa': 0.4697471082210541}`