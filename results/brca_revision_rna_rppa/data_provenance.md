# BRCA Cohort Provenance

- label source: `C:\Users\arnav\OneDrive\Desktop\myZbook\zbookBackup\Vth Sem\BTP_research\Multimodal-GNN-for-Cancer-Subtype-Clasification-main (1)\Multimodal-GNN-for-Cancer-Subtype-Clasification-main\data\cancer\brca_subtype.csv`
- TCGA directory: `C:\Users\arnav\OneDrive\Desktop\myZbook\zbookBackup\6thSem\BTP\TCGA-BRCA\TCGA-BRCA`
- selected modalities: `['rna', 'rppa']`
- labelled patients available from the subtype file: `1045`
- patients retained in the selected cohort: `840`
- excluded labelled patients: `205`

## Modality Coverage
- `rna`: `1095` patients with available measurements
- `mirna`: `1079` patients with available measurements
- `rppa`: `881` patients with available measurements
- `methyl`: `791` patients with available measurements

## Selected Cohort Labels
- `{'LumA': 433, 'LumB': 177, 'Basal': 155, 'Her2': 75}`

## Top Exclusion Reasons
- `missing_rppa`: `203` patients
- `missing_rna`: `1` patients
- `missing_rna_rppa`: `1` patients