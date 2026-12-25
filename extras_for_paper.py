"""
Extra analyses for the revised paper (run AFTER all_outputs_for_paper_v2.py, in the same folder as the Excel files).

  A. Clipping at zero: R2 of the linear model before/after setting negative predictions to zero (first repetition),
     and the range of the predictions of EWL and pH_out                      -> 9_clipping_and_ranges.csv
  B. Log-transformed targets (positive predictions by construction), same condition-grouped folds as the main analysis
     (COD_out, Dye_out, TSS_out, Tur_out; metrics on the original scale)      -> 10_log_target_grouped_cv.csv
  C. SHAP: mean |SHAP| (%) with all inputs and without SEC, all 90 records    -> 4_shap_mean_abs.csv, 4b_shap_without_SEC.csv
     (needs shap; pip install shap)
"""
import glob, os, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
warnings.filterwarnings("ignore")
try:
    import xgboost as xgb; HAS_XGB = True
except Exception:
    HAS_XGB = False
try:
    import shap; HAS_SHAP = True
except Exception:
    HAS_SHAP = False; print("shap not installed -> part C skipped (pip install shap)")

DATA_DIR = ""; OUT_DIR = "paper_outputs"; NREP = 20; SEED = 0
RUN_A = True; RUN_B = True; RUN_C = True      # set RUN_A and RUN_B to False to run only the SHAP part (C)
FILES = {"COD_out": "COD", "Dye_out": "color", "ElC": "ElC", "pH_out": "pH", "TSS_out": "TSS", "Turb_out": "Turbidity"}
CONC = ["COD_out", "Dye_out", "TSS_out", "Turb_out"]

def make(m):
    d = {"LR": LinearRegression(), "RF": RandomForestRegressor(random_state=SEED),
         "GB": GradientBoostingRegressor(random_state=SEED)}
    if HAS_XGB: d["XGBoost"] = xgb.XGBRegressor(random_state=SEED)
    return d[m]
MODELS = ["LR", "RF", "GB"] + (["XGBoost"] if HAS_XGB else [])

def find_file(prefix):
    hits = [f for f in glob.glob(DATA_DIR + prefix + "*.xlsx") if "~$" not in f]
    exact = [f for f in hits if os.path.basename(f).split(".")[0] == prefix]
    return sorted(exact or hits, key=len)[0]

def load(t):
    d = pd.read_excel(find_file(FILES[t])); n = 6 if t == "pH_out" else 7
    d = d.iloc[:, :n].copy()
    d.columns = ["HRT", "ElD", "ElM", "EnC", "pH_in"] + ([] if t == "pH_out" else ["inf"]) + ["y"]
    d["cond"] = d.ElM.astype(str) + "_" + d.ElD.astype(str) + "_" + d.HRT.astype(str)
    return d

def r2(y, p): return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)

# ---------------- A. clipping and prediction ranges ----------------
rows = []
for t in (FILES if RUN_A else []):
    o = pd.read_csv(f"{OUT_DIR}/oof_predictions_{t}.csv"); y = o.y_obs.values
    for m in ["LR", "RF", "GB", "XGBoost", "XGB_shallow"]:
        c = f"with_EnC|{m}"
        if c not in o: continue
        p = o[c].values
        rows.append(dict(target=t, model=m, n_negative=int((p < 0).sum()) if t in CONC + ["ElC"] else 0,
                         R2=r2(y, p), R2_after_clipping=r2(y, np.clip(p, 0, None)) if t in CONC + ["ElC"] else np.nan,
                         pred_min=p.min(), pred_max=p.max(), obs_min=y.min(), obs_max=y.max()))
if RUN_A: pd.DataFrame(rows).round(4).to_csv(f"{OUT_DIR}/9_clipping_and_ranges.csv", index=False)
if RUN_A:
    print("A done: 9_clipping_and_ranges.csv")

# ---------------- B. log-transformed targets (same folds as the main analysis) ----------------
rows = []
for t in (CONC if RUN_B else []):
    d = load(t); base = [c for c in d.columns if c not in ("y", "cond")]; X = d[base].values; y = d.y.values
    conds = d.cond.values; uc = np.unique(conds)
    rng = np.random.default_rng(SEED * 1000 + 17)
    assign = [dict(zip(uc, rng.permutation(len(uc)))) for _ in range(NREP)]      # identical to the main analysis
    for m in MODELS:
        res = []
        for rep in range(NREP):
            g = np.array([assign[rep][c] for c in conds]); oof = np.zeros(len(y))
            for tr, te in GroupKFold(5).split(X, y, g):
                oof[te] = np.exp(make(m).fit(X[tr], np.log(y[tr])).predict(X[te]))
            rm = np.sqrt(np.mean((y - oof) ** 2))
            res.append(dict(R2=r2(y, oof), CVRMSE=rm / y.mean() * 100, PBIAS=np.sum(y - oof) / np.sum(y) * 100, MAE=np.mean(np.abs(y - oof))))
        dfr = pd.DataFrame(res)
        row = dict(target=t, model=m, n_negative=0)
        for k in ["R2", "CVRMSE", "PBIAS", "MAE"]:
            row[k + "_mean"] = dfr[k].mean(); row[k + "_sd"] = dfr[k].std()
        rows.append(row); print("B", t, m, round(row["R2_mean"], 3), flush=True)
if RUN_B: pd.DataFrame(rows).round(4).to_csv(f"{OUT_DIR}/10_log_target_grouped_cv.csv", index=False)

# ---------------- C. SHAP ----------------
if HAS_SHAP and RUN_C:
    out_all, out_noSEC = [], []
    for t in FILES:
        d = load(t); y = d.y.values; base = [c for c in d.columns if c not in ("y", "cond")]
        for tag, feats, store in [("all", base, out_all), ("noSEC", [c for c in base if c != "EnC"], out_noSEC)]:
            X = d[feats]
            for m in MODELS:
                try:
                    mod = make(m).fit(X, y)
                    ex = shap.Explainer(mod, X) if m == "LR" else shap.Explainer(mod)
                    sv = np.abs(ex(X).values).mean(axis=0)
                    for f, v in zip(feats, sv / sv.sum() * 100):
                        store.append(dict(target=t, model=m, feature=f, importance_pct=v))
                except Exception as e:
                    print("SHAP failed for", t, m, tag, "->", e)
    pd.DataFrame(out_all).to_csv(f"{OUT_DIR}/4_shap_mean_abs.csv", index=False)
    pd.DataFrame(out_noSEC).to_csv(f"{OUT_DIR}/4b_shap_without_SEC.csv", index=False)
    print("C done: 4_shap_mean_abs.csv, 4b_shap_without_SEC.csv")
print("Done.")