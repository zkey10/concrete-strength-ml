# Data

| File | What it is | Source and licence |
| --- | --- | --- |
| `Concrete_Data.xls` | 1,030 laboratory mixes: 7 ingredients (kg/m³), age (days), compressive strength (MPa) | Yeh, I. (1998). *Concrete Compressive Strength* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PK67. CC BY 4.0 |
| `SCM-based concrete.xlsx` | 1,456 SCM-blended mixes from 136 publications in 27 countries (fly ash, slag, silica fume), with 28-day cylinder compressive strength and other properties | *A global dataset of SCM-blended concrete and its properties*, Mendeley Data, V2 (2025), University of New South Wales. https://doi.org/10.17632/npwgdyy4np.2. CC BY 4.0 |
| `lab_reference_mix.csv` | One laboratory reference mix (CEM I 42.5R, w/c 0.46, superplasticizer), 17-litre batch quantities, 7- and 28-day strength of 100 × 200 mm cylinders | Own experiment |

Both public datasets are included unchanged. The notebook renames columns and filters rows; every removed SCM row and the reason for it is saved in `results/scm_rows_removed.csv`.
