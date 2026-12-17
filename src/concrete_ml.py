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
