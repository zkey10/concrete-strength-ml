"""Helper functions for the concrete compressive strength project.

Everything here is used by notebooks/concrete_strength_ml.ipynb.
All mix quantities are in kg per m³ of concrete, strengths in MPa.
"""

import numpy as np
import pandas as pd

# Short column names used throughout the project
UCI_COLUMNS = ["cement", "slag", "fly_ash", "water", "superplasticizer",
               "coarse_agg", "fine_agg", "age", "strength"]

RECIPE_COLUMNS = ["cement", "slag", "fly_ash", "water", "superplasticizer",
                  "coarse_agg", "fine_agg"]

# Embodied carbon factors, cradle to gate (A1–A3), in kg CO2e per kg of material.
# Sources (see README):
#   cement, slag, fly ash : MPA Fact Sheet 18 "Embodied CO2e of UK cements", Rev 4 (2025)
#   superplasticizer      : EFCA model EPD, plasticizers & superplasticizers,
#                           EPD-EFC-20210198-IBG1-EN (2021)
#   aggregates            : IStructE, "How to specify lower carbon concrete" (~4 kg CO2e/t)
#   silica fume           : treated as a by-product with no allocated burden (0),
#                           as in Nature Communications 14, 4574 (2023), Supplementary Information
#   water                 : negligible
CO2_FACTORS = {
    "cement": 0.840,
    "slag": 0.155,
    "fly_ash": 0.022,
    "silica_fume": 0.0,
    "superplasticizer": 1.53,
    "coarse_agg": 0.004,
    "fine_agg": 0.004,
    "water": 0.0,
}


def load_uci(path):
    """Load the UCI Concrete_Data.xls file and give the columns short names.

    The file's columns are always in the same order, so we rename by position.
    """
    df = pd.read_excel(path)
    df.columns = UCI_COLUMNS
    return df


def add_features(df):
    """Add engineering features to a table of mixes.

    binder     : all cementitious material (cement + slag + fly ash + silica fume)
    w_b_ratio  : water / binder (Abrams' law)
    log_age    : log of curing age, which straightens the hydration curve
    *_frac     : share of the binder that is each SCM
    sp_per_binder, agg_binder : admixture dose and paste richness
    """
    m = df.copy()
    if "silica_fume" not in m.columns:
        m["silica_fume"] = 0.0
    m["binder"] = m["cement"] + m["slag"] + m["fly_ash"] + m["silica_fume"]
    m["w_b_ratio"] = m["water"] / m["binder"]
    m["log_age"] = np.log(m["age"])
    m["slag_frac"] = m["slag"] / m["binder"]
    m["fly_ash_frac"] = m["fly_ash"] / m["binder"]
    m["sf_frac"] = m["silica_fume"] / m["binder"]
    m["sp_per_binder"] = m["superplasticizer"] / m["binder"]
    m["agg_binder"] = (m["coarse_agg"] + m["fine_agg"]) / m["binder"]
    return m


def embodied_co2(df, factors=CO2_FACTORS):
    """Embodied CO2e of each mix in kg per m³ (cradle to gate)."""
    total = pd.Series(0.0, index=df.index)
    for material, factor in factors.items():
        if material in df.columns:
            total += df[material] * factor
    return total


def per_m3(batch_kg, batch_volume_m3):
    """Convert a lab batch (kg of each ingredient) to kg per m³."""
    return {k: v / batch_volume_m3 for k, v in batch_kg.items()}


def clean_scm_dataset(raw):
    """Rename and quality-check the SCM-blended concrete dataset.

    Returns (kept, removed). `removed` has a `reason` column explaining
    why each row failed the physical-consistency checks.
    """
    scm = raw.copy()
    scm.columns = scm.columns.str.strip()
    rename_map = {
        "Mix ID": "mix_id",
        "Cement(kg/m3)": "cement",
        "Water(kg/m3)": "water",
        "Coarse aggregate(kg/m3)": "coarse_agg",
        "Fine aggregate(kg/m3)": "fine_agg",
        "FA (kg/m3)": "fly_ash",
        "SF (kg/m3)": "silica_fume",
        "GGBFS (kg/m3)": "slag",
        "SP (kg/m3)": "superplasticizer",
        "Cylinder compressive strength (MPa)": "strength",
        "Reference": "reference",
    }
    scm = scm.rename(columns=rename_map)[list(rename_map.values())].copy()
    scm["age"] = 28                                   # all strengths are 28-day values
    scm["paper"] = scm["mix_id"].astype(str).str.split("_").str[0]

    scm = add_features(scm)
    ingredients = ["cement", "water", "coarse_agg", "fine_agg",
                   "fly_ash", "slag", "silica_fume", "superplasticizer"]
    scm["total_mass"] = scm[ingredients].sum(axis=1)

    reason = pd.Series("", index=scm.index)
    reason[(scm["total_mass"] < 2000) | (scm["total_mass"] > 2800)] = "impossible density (outside 2000–2800 kg/m³)"
    reason[scm["fine_agg"] == 0] = "no fine aggregate (pervious concrete)"
    reason[(scm["w_b_ratio"] < 0.2) & (scm["strength"] < 50)] = "w/b < 0.2 but strength < 50 MPa"
    reason[(scm["paper"] == "R135") & (scm["w_b_ratio"] > 1.0)] = "w/b > 1.0 but 24–29 MPa"
    reason[scm["mix_id"] == "R98_mix3"] = "19 kg/m³ cement, w/b 0.90, 37 MPa"

    removed = scm[reason != ""].assign(reason=reason[reason != ""])
    kept = scm[reason == ""].copy()
    return kept, removed


# ---------------------------------------------------------------------------
# Shortcut for predicting new recipes (used by notebooks/try_your_mix.ipynb)
# ---------------------------------------------------------------------------

UCI_FEATURES = ["cement", "slag", "fly_ash", "water", "superplasticizer", "coarse_agg",
                "fine_agg", "age", "binder", "w_b_ratio", "log_age"]

MULTI_FEATURES = ["cement", "slag", "fly_ash", "silica_fume", "water", "superplasticizer",
                  "coarse_agg", "fine_agg", "age", "w_b_ratio", "slag_frac", "fly_ash_frac",
                  "sf_frac", "sp_per_binder", "agg_binder"]


def train_models(data_dir):
    """Train the two final models used in the project.

    Returns a dict with:
      uci_model      : gradient boosting trained on the UCI data (any age)
      combined_model : physics-constrained model trained on UCI + SCM data
      uci, scm       : the cleaned training tables (with features)
    """
    from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
    from pathlib import Path

    data_dir = Path(data_dir)
    uci = add_features(load_uci(data_dir / "Concrete_Data.xls").drop_duplicates()
                       .reset_index(drop=True))

    scm, _ = clean_scm_dataset(pd.read_excel(data_dir / "SCM-based concrete.xlsx"))
    key = RECIPE_COLUMNS + ["age"]
    uci_keys = set(map(tuple, uci[key].round(1).values))
    dup_papers = scm.loc[scm[key].round(1).apply(tuple, axis=1).isin(uci_keys), "paper"].unique()
    scm = scm[~scm["paper"].isin(dup_papers)].reset_index(drop=True)

    uci_model = GradientBoostingRegressor(n_estimators=500, learning_rate=0.05,
                                          max_depth=4, random_state=42)
    uci_model.fit(uci[UCI_FEATURES].astype(float), uci["strength"])

    both = pd.concat([uci, scm], ignore_index=True)
    combined_model = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05,
                                                   max_leaf_nodes=31,
                                                   monotonic_cst={"w_b_ratio": -1, "age": 1},
                                                   random_state=42)
    combined_model.fit(both[MULTI_FEATURES].astype(float), both["strength"])
    return {"uci_model": uci_model, "combined_model": combined_model, "uci": uci, "scm": scm}


def predict_mix(models, mix, ages=(3, 7, 28, 56, 90)):
    """Predict strength of one mix (dict of kg/m³) at several ages with both models."""
    rows = []
    for age in ages:
        m = add_features(pd.DataFrame([{**mix, "age": age}]))
        row = {"age (days)": age,
               "combined model (MPa)": round(float(models["combined_model"].predict(
                   m[MULTI_FEATURES].astype(float))[0]), 1)}
        if m["silica_fume"].iloc[0] == 0:         # the UCI model has never seen silica fume
            row["UCI model (MPa)"] = round(float(models["uci_model"].predict(
                m[UCI_FEATURES].astype(float))[0]), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def similar_mixes(models, mix, n=5):
    """The n most similar training mixes (by w/b, binder and binder composition) at 28 days."""
    pool = pd.concat([models["uci"].assign(source="UCI"), models["scm"].assign(source="SCM")],
                     ignore_index=True)
    pool = pool[pool["age"] == 28]
    cols = ["w_b_ratio", "binder", "slag_frac", "fly_ash_frac", "sf_frac", "sp_per_binder"]
    target = add_features(pd.DataFrame([{**mix, "age": 28}]))[cols].iloc[0]
    scale = pool[cols].std().replace(0, 1)
    dist = (((pool[cols] - target) / scale) ** 2).sum(axis=1) ** 0.5
    out = pool.assign(distance=dist.round(2)).nsmallest(n, "distance")
    return out[["source", "cement", "slag", "fly_ash", "silica_fume", "water",
                "superplasticizer", "w_b_ratio", "strength", "distance"]].round(2)
