# Machine learning for concrete strength and low-carbon mix design

Predicting the compressive strength of concrete from its mix design, using the model to study how much cement can be replaced by slag, and testing honestly whether a model trained on published data can predict concrete from a different laboratory.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zkey10/concrete-strength-ml/blob/main/notebooks/concrete_strength_ml.ipynb)

**Author:** Zaki Kalid Ahmed, civil engineering student (construction materials and sustainable concrete)
**Tools:** Python, pandas, scikit-learn, matplotlib

---

## Key results

| Question | Result |
| --- | --- |
| How accurate is the best model (gradient boosting)? | **R² = 0.947, MAE = 2.6 MPa** on a held-out test set |
| How accurate is it on **recipes it has never seen**? | **R² = 0.89** with recipe-grouped cross-validation (the honest number) |
| How much CO₂ does slag save? | Replacing **30% of cement** with GGBS cuts embodied CO₂ by **23%** with no loss in 28-day strength; **50%** cuts it by **39%** with no meaningful loss at 90 days |
| Does it predict concrete from another lab? | **No, not reliably.** On a real lab mix it predicted 37 MPa vs **61.7 MPa measured**. Across datasets, R² falls to 0.43–0.61 |

The main finding: **mix proportions alone cannot predict strength across laboratories.** Published mixes with nearly the same water/binder ratio differ by up to 50 MPa between studies, because cement class, aggregates, admixtures and test methods are not recorded. A model learns the *typical* concrete and needs **local calibration data** for a specific lab's materials.

---

## Try your own mix

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zkey10/concrete-strength-ml/blob/main/notebooks/try_your_mix.ipynb)

Open `notebooks/try_your_mix.ipynb` in Colab, type a recipe into the form (kg/m³, or kg per lab batch), and click **Runtime → Run all**. In about 20 seconds you get the predicted strength at 3–90 days, the water/binder ratio, embodied CO₂, the most similar mixes in the training data, and a warning if the mix is unlike anything the models have seen.

## Web predictor

**Live page:** https://zkey10.github.io/concrete-strength-ml/

A webpage version of the predictor (`docs/index.html`) runs both trained models directly in the browser: enter a mix per m³ or per lab batch, with presets for the lab reference mix and four example mixes, and see predicted strength from 3 to 90 days, w/b, embodied CO₂, a strength-development chart and the most similar known mixes. The models are exported by `scripts/export_web_model.py`, which also checks that the exported trees give the same predictions as scikit-learn.

---

## 1. Model performance

Inputs: cement, slag, fly ash, water, superplasticizer, coarse and fine aggregate (kg/m³) and age (days), plus three engineered features: total binder, **water/binder ratio** and log(age).

| Model | R² | MAE (MPa) | RMSE (MPa) |
| --- | --- | --- | --- |
| Linear regression (baseline) | 0.814 | 5.71 | 7.45 |
| Random forest | 0.919 | 3.45 | 4.92 |
| **Gradient boosting** | **0.947** | **2.64** | **3.98** |

![Predicted vs measured](results/figures/04_predicted_vs_measured.png)

### Honest evaluation: three cross-validation schemes

In this dataset the **same recipe is tested at several ages**, so a random split lets the model see a recipe's 7-day result during training and be tested on its 28-day result.

| Scheme | Mean R² | Worst fold |
| --- | --- | --- |
| Shuffled 5-fold | 0.941 | 0.934 |
| **Grouped by recipe** (all ages of a recipe kept together) | **0.892** | 0.862 |
| Unshuffled 5-fold (blocks of the file ≈ different source studies) | 0.669 | 0.262 |

The model generalises well to **new recipes** of familiar types, but much less well to **types of concrete it has seen little of**.

### What the model gets wrong

The largest errors are **under-predictions of high-strength, low-w/b mixes** with superplasticizer and slag. Mixes above 60 MPa are only about 8% of the data, and tree models cannot predict above the strongest similar mixes they were trained on. The model's errors are therefore mostly on the conservative (safe) side.

## 2. What drives strength

![Feature importance](results/figures/05_feature_importance.png)

The **water/binder ratio** is the most important input, followed by **curing age**. The model learned Abrams' law and the hydration curve from data alone:

![Partial dependence](results/figures/06_partial_dependence.png)

## 3. Sustainability: slag replacement and embodied carbon

At 28 days, mixes in the 35–45 MPa range containing at least 150 kg/m³ of slag + fly ash have a median embodied carbon of **207 kg CO₂e/m³**, versus **339 kg CO₂e/m³** for mixes with no SCMs (**39% lower**).

![Strength vs CO2](results/figures/07_strength_vs_co2.png)

Using the model on a reference mix (380 kg/m³ binder, w/b 0.46), replacing cement with GGBS while keeping total binder and w/b constant:

| Slag | 7 days (MPa) | 28 days (MPa) | 90 days (MPa) | CO₂e (kg/m³) | CO₂e saving |
| --- | --- | --- | --- | --- | --- |
| 0% | 28.1 | 42.9 | 52.1 | 332 | 0% |
| 30% | 24.4 | 42.8 | 52.9 | 254 | 23% |
| 50% | 20.8 | 40.2 | 50.8 | 202 | 39% |

![Slag replacement](results/figures/08_slag_replacement.png)

The strength penalty shrinks with age (for 50% slag: about −26% at 7 days, −6% at 28 days and −2.5% at 90 days), which matches slag's slow, latent-hydraulic reaction. Above 50% replacement there is too little training data for reliable predictions.

## 4. Does it work on another lab's concrete?

### A real laboratory mix

A reference mix was cast and tested: **CEM I 42.5R**, 350 kg/m³ cement, w/c 0.46, 7.1 kg/m³ superplasticizer, 100 × 200 mm cylinders (`data/lab_reference_mix.csv`).

| Age | Measured | Predicted (UCI model) | Predicted (UCI + SCM data) |
| --- | --- | --- | --- |
| 7 days | 46.8 MPa | 23.9 MPa | 21.2 MPa |
| 28 days | 61.7 MPa | 37.1 MPa | 36.9 MPa |

Every ingredient lies inside the training ranges, but the **combination** (moderate w/c with superplasticizer and a rapid-hardening cement) does not occur in the UCI data: its comparable mixes are wetter, richer in cement and contain no superplasticizer.

### A second dataset from 136 publications

The model was also combined with a literature-compiled dataset of SCM concrete (1,314 mixes after cleaning):

| Test | R² | MAE (MPa) |
| --- | --- | --- |
| Train on UCI → test on SCM dataset | 0.427 | 10.3 |
| Train on SCM dataset → test on UCI (28 days) | 0.611 | 6.9 |
| Combined model, unseen **recipes** (UCI) | 0.873 | 4.1 |
| Combined model, unseen **papers** (SCM) | 0.568 | 8.5 |

Among **163 published superplasticized mixes** with w/b 0.42–0.50, the median 28-day strength is **38.2 MPa**, close to the model's prediction, and **88% are weaker than the lab mix**. Average strength per paper ranges from **16.6 to 66.1 MPa** at similar w/b.

![Lab mix vs published mixes](results/figures/09_lab_mix_vs_published.png)

**Conclusion:** the model predicts the typical concrete for a given mix design well. To predict a specific laboratory's concrete it needs that lab's own data, or inputs describing material quality such as cement strength class. This agrees with the limitation reported for Meta and the University of Illinois' open-source BOxCrete model ([arXiv:2603.21525](https://arxiv.org/abs/2603.21525)).

---

## Data quality steps

- 25 exact duplicate rows removed from the UCI data.
- SCM dataset: 20 rows removed by physical-consistency checks (impossible density outside 2,000–2,800 kg/m³, pervious concrete with no sand, or w/b inconsistent with strength). Each removal and its reason is listed in `results/scm_rows_removed.csv`.
- 122 SCM rows (one source study) duplicated the UCI data and were removed before any cross-dataset test.

## Embodied carbon factors (cradle to gate, A1–A3)

| Material | kg CO₂e/kg | Source |
| --- | --- | --- |
| CEM I Portland cement | 0.840 | [MPA Fact Sheet 18, Rev 4 (2025)](https://sustainableconcrete.org.uk/getattachment/Publications/FS_18_Embodied_CO2e.pdf.aspx?lang=en-GB) |
| GGBS | 0.155 | MPA Fact Sheet 18 (economic allocation) |
| Fly ash | 0.022 | MPA Fact Sheet 18 (economic allocation) |
| Superplasticizer | 1.53 | [EFCA model EPD EPD-EFC-20210198-IBG1-EN](https://esp.sika.com/dam/dms/es01/w/EPD-IBU-Sikament-03PS_en-GB.pdf) |
| Aggregates | 0.004 | [IStructE, How to specify lower carbon concrete](https://www.istructe.org/resources/guidance/how-to-specify-lower-carbon-concrete/) |
| Silica fume, water | 0 | By-product / negligible |

These are UK/European averages. Values for a specific project should come from the supplier's EPDs.

## Limitations

- Laboratory data only: no field variability, workability or durability.
- The SCM dataset has 28-day strengths only and contains no plain-cement mixes.
- Neither dataset records cement strength class, aggregate type, admixture type, curing or specimen geometry.
- Only one external laboratory mix so far. More mixes are needed for calibration.

## Repository structure

```
├── notebooks/concrete_strength_ml.ipynb   full analysis, with outputs
├── notebooks/try_your_mix.ipynb           shortcut: predict strength for a new recipe
├── docs/                                  web predictor (GitHub Pages)
├── scripts/export_web_model.py            exports the models for the web page
├── src/concrete_ml.py                     features, CO₂ factors, data cleaning, prediction helpers
├── data/                                  datasets and the lab mix (see data/README.md)
├── results/                               figures and result tables (CSV, JSON)
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/zkey10/concrete-strength-ml.git
cd concrete-strength-ml
pip install -r requirements.txt
jupyter notebook notebooks/concrete_strength_ml.ipynb
```

Or click **Open in Colab** at the top of this page and choose **Runtime → Run all**. The first cell downloads the data and code automatically (about 1–2 minutes to run).

## Data sources and licences

- **UCI Concrete Compressive Strength:** Yeh, I. (1998). UCI Machine Learning Repository. [doi.org/10.24432/C5PK67](https://doi.org/10.24432/C5PK67). CC BY 4.0.
- **A global dataset of SCM-blended concrete and its properties:** Mendeley Data, V2 (2025), University of New South Wales. [doi.org/10.17632/npwgdyy4np.2](https://doi.org/10.17632/npwgdyy4np.2). CC BY 4.0. Column names were shortened and rows were filtered as described above.
- **Laboratory reference mix:** own experiment.

Code is released under the MIT licence.
