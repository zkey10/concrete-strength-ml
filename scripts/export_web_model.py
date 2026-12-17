"""Exports the two trained models to docs/model.json for the web predictor (docs/index.html),
then checks that the exported trees give the same predictions as scikit-learn."""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from concrete_ml import *
m = train_models(ROOT / "data")

def r(x, d=5): return float(round(float(x), d))

# UCI gradient boosting: pred = init + lr * sum(tree leaf values); go left if x[f] <= thr
gb = m["uci_model"]
trees = []
for est in gb.estimators_[:, 0]:
    t = est.tree_
    trees.append([[int(t.feature[i]), float(t.threshold[i]), int(t.children_left[i]),
                   int(t.children_right[i]), r(t.value[i][0][0], 6)] for i in range(t.node_count)])
uci = {"features": UCI_FEATURES, "init": r(gb.init_.constant_[0][0], 6),
       "lr": gb.learning_rate, "trees": trees}

# Combined HistGradientBoosting: pred = baseline + sum(leaf values); go left if x[f] <= thr
hgb = m["combined_model"]
htrees = []
for pr in hgb._predictors:
    nodes = pr[0].nodes
    htrees.append([[int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"]),
                    int(n["is_leaf"]), r(n["value"], 6)] for n in nodes])
comb = {"features": MULTI_FEATURES, "baseline": r(np.ravel(hgb._baseline_prediction)[0], 6), "trees": htrees}

# Similar-mix pool (28-day mixes) and training ranges
pool = pd.concat([m["uci"].assign(source="UCI"), m["scm"].assign(source="SCM")], ignore_index=True)
p28 = pool[pool["age"] == 28]
cols = ["cement","slag","fly_ash","silica_fume","water","superplasticizer","coarse_agg","fine_agg","strength"]
sim_cols = ["w_b_ratio","binder","slag_frac","fly_ash_frac","sf_frac","sp_per_binder"]
poolj = {"cols": ["source"] + cols, "rows": [[s] + [r(v, 2) for v in row] for s, row in zip(p28["source"], p28[cols].values)],
         "scale": {c: r(p28[c].std() or 1, 6) for c in sim_cols}}
ranges = {c: [r(pool[c].min(), 1), r(pool[c].max(), 1)] for c in RECIPE_COLUMNS + ["silica_fume"]}
out = {"uci": uci, "combined": comb, "pool": poolj, "ranges": ranges, "co2": CO2_FACTORS}
json.dump(out, open(ROOT / "docs" / "model.json", "w"), separators=(",", ":"))

# ---- verify: pure-python evaluator (same logic as the JS) vs sklearn ----
def walk(tree, x, hist):
    i = 0
    while True:
        n = tree[i]
        if hist:
            if n[4]: return n[5]
        elif n[2] == -1: return n[4]
        i = n[2] if x[n[0]] <= n[1] else n[3]

def pred_uci(x): return uci["init"] + uci["lr"] * sum(walk(t, x, False) for t in uci["trees"])
def pred_comb(x): return comb["baseline"] + sum(walk(t, x, True) for t in comb["trees"])

rng = np.random.default_rng(0)
test = add_features(pool.sample(300, random_state=1)[RECIPE_COLUMNS + ["silica_fume", "age"]].reset_index(drop=True))
uci_rows = test[test["silica_fume"] == 0]
d1 = np.abs(m["uci_model"].predict(uci_rows[UCI_FEATURES].astype(float)) - [pred_uci(x) for x in uci_rows[UCI_FEATURES].astype(float).values]).max()
d2 = np.abs(m["combined_model"].predict(test[MULTI_FEATURES].astype(float)) - [pred_comb(x) for x in test[MULTI_FEATURES].astype(float).values]).max()
print("max abs diff UCI model:", d1, "| combined model:", d2)
import os; print("model.json size KB:", os.path.getsize(ROOT / "docs" / "model.json") // 1024)
