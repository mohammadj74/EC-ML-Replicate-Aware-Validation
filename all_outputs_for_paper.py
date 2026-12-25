"""
ALL outputs needed for the revised JECE paper  (version 2).
Models: LR, RF, GB, XGBoost (+ XGB_shallow as a sensitivity check).
Run in PyCharm/Colab. Edit only the CONFIG block.

Outputs (folder OUT_DIR):
  1_random_split_rs2.csv        record-level 80/20 split (random seed 2), for comparison only
  2_grouped_cv_mean_sd.csv      condition-grouped 5-fold CV x NREP repeats (mean +- SD) for four input sets:
                                  with_EnC    : all inputs
                                  without_EnC : all inputs except energy consumption
                                  no_influent : only TT, ED, EM and EnC (no pH_in, no influent variable)
                                  no_inf_var  : all inputs except the influent variable (pH_in kept)
  3_negative_predictions.csv    number/minimum of negative predictions (out-of-fold)
  4_shap_mean_abs.csv           mean |SHAP| (%) per model/target (needs shap)
  5_faraday_check.csv           measured vs theoretical (Faraday) electrode mass loss
  6_leave_series_out.csv        leave-one-reactor-series-out validation (transfer to a new series)
  7_hyperparameters.csv         all hyperparameters actually used (defaults of the installed libraries)
  8_versions.txt                Python / library versions
  oof_predictions_<target>.csv  out-of-fold predictions of repetition 1
All input sets and models share the SAME fold assignments (paired comparison).
"""
import os, glob, platform, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, GroupKFold, LeaveOneGroupOut
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
import sklearn
warnings.filterwarnings("ignore")
try:
    import xgboost as xgb; HAS_XGB = True
except Exception:
    HAS_XGB = False; print("xgboost not installed -> pip install xgboost")
try:
    import shap; HAS_SHAP = True
except Exception:
    HAS_SHAP = False; print("shap not installed -> pip install shap")

# ----------------------------- CONFIG ---------------------------------------
DATA_DIR = ""                                   # folder with the six Excel files (end with / or \\)
FILES = {"COD_out": "COD", "Dye_out": "color", "ElC": "ElC",
         "pH_out": "pH", "TSS_out": "TSS", "Turb_out": "Turbidity"}   # file-name prefixes (found automatically)
OUT_DIR = "paper_outputs"; NREP = 20; SEED = 0
NONNEG = ["COD_out", "Dye_out", "ElC", "TSS_out", "Turb_out"]
# Excel columns (first ones only; ave/min/max/std columns are ignored):
#   HRT(=TT), ElD(=ED), ElM(=EM; 1 = Al, 2 = Fe), EnC(=SEC), pH_in, <influent variable>, <target>
# ----------------------------------------------------------------------------
def make(m):
    d = {"LR": LinearRegression(),
         "RF": RandomForestRegressor(random_state=SEED),
         "GB": GradientBoostingRegressor(random_state=SEED)}
    if HAS_XGB:
        d["XGBoost"] = xgb.XGBRegressor(random_state=SEED)
        d["XGB_shallow"] = xgb.XGBRegressor(random_state=SEED, max_depth=3, learning_rate=0.1)
    return d[m]
MODELS = ["LR", "RF", "GB"] + (["XGBoost", "XGB_shallow"] if HAS_XGB else [])
SHAP_MODELS = [m for m in MODELS if m != "XGB_shallow"]

def find_file(prefix):
    hits = [f for f in glob.glob(DATA_DIR + prefix + "*.xlsx") if "~$" not in f]
    hits = [f for f in hits if os.path.basename(f).split(".")[0].rstrip(".") == prefix] or hits
    assert len(hits) >= 1, f"file for '{prefix}' not found in '{DATA_DIR}'"
    return sorted(hits, key=len)[0]

def load(t):
    d = pd.read_excel(find_file(FILES[t]))
    n = 6 if t == "pH_out" else 7
    d = d.iloc[:, :n].copy()
    d.columns = ["HRT", "ElD", "ElM", "EnC", "pH_in"] + ([] if t == "pH_out" else ["inf"]) + ["y"]
    assert not d.isna().any().any(), f"missing values in {t}"
    d["cond"] = d.ElM.astype(str) + "_" + d.ElD.astype(str) + "_" + d.HRT.astype(str)
    d["series"] = d.ElM.astype(str) + "_" + d.ElD.astype(str)
    assert d.cond.nunique() == 30 and len(d) == 90, "expected 30 conditions x 3 replicates"
    return d

def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    rmse = np.sqrt(np.mean((y - p) ** 2))
    return dict(MAE=np.mean(np.abs(y - p)), RMSE=rmse,
                R2=1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2),
                CVRMSE=rmse / y.mean() * 100,
                PBIAS=np.sum(y - p) / np.sum(y) * 100)        # positive = underestimation

os.makedirs(OUT_DIR, exist_ok=True)
data = {t: load(t) for t in FILES}
r1, r2rows, negrows, shaprows, loso = [], [], [], [], []

for t, d in data.items():
    base = [c for c in d.columns if c not in ("y", "cond", "series")]
    sets = {"with_EnC": base,
            "without_EnC": [c for c in base if c != "EnC"],
            "no_influent": [c for c in base if c not in ("inf", "pH_in")]}
    if "inf" in base: sets["no_inf_var"] = [c for c in base if c != "inf"]
    y = d.y.values; conds = d.cond.values; uc = np.unique(conds)
    rng = np.random.default_rng(SEED * 1000 + 17)
    assign = [dict(zip(uc, rng.permutation(len(uc)))) for _ in range(NREP)]    # shared fold assignments
    oof_store = {}
    for fs_name, feats in sets.items():
        X = d[feats].values
        for m in MODELS:
            if fs_name == "with_EnC":
                # (1) record-level split, comparison only
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=2)
                p = make(m).fit(Xtr, ytr).predict(Xte)
                r1.append(dict(target=t, model=m, n_test=len(yte), **metrics(yte, p),
                               n_negative=int((p < 0).sum()) if t in NONNEG else 0))
                # (6) leave-one-series-out
                oofs = np.zeros(len(y))
                for tr, te in LeaveOneGroupOut().split(X, y, d.series.values):
                    oofs[te] = make(m).fit(X[tr], y[tr]).predict(X[te])
                loso.append(dict(target=t, model=m, **metrics(y, oofs),
                                 n_negative=int((oofs < 0).sum()) if t in NONNEG else 0))
            # (2) repeated condition-grouped CV
            res, negs, mins = [], [], []
            for rep in range(NREP):
                g = np.array([assign[rep][c] for c in conds])
                oof = np.zeros(len(y))
                for tr, te in GroupKFold(5).split(X, y, g):
                    oof[te] = make(m).fit(X[tr], y[tr]).predict(X[te])
                res.append(metrics(y, oof)); negs.append((oof < 0).sum()); mins.append(oof.min())
                if rep == 0: oof_store[(fs_name, m)] = oof
            dfr = pd.DataFrame(res)
            row = dict(target=t, inputs=fs_name, model=m)
            for k in ["MAE", "RMSE", "R2", "CVRMSE", "PBIAS"]:
                row[k + "_mean"] = dfr[k].mean(); row[k + "_sd"] = dfr[k].std()
            r2rows.append(row)
            negrows.append(dict(target=t, inputs=fs_name, model=m,
                                mean_n_negative=float(np.mean(negs)) if t in NONNEG else 0,
                                min_prediction=float(np.min(mins))))
            print(t, fs_name, m, round(row["R2_mean"], 3), flush=True)
    pd.DataFrame({"y_obs": y, "cond": conds,
                  **{f"{k[0]}|{k[1]}": v for k, v in oof_store.items()}}).to_csv(
        f"{OUT_DIR}/oof_predictions_{t}.csv", index=False)
    if HAS_SHAP:                                           # (4) mean |SHAP|, all 90 records, with EnC
        X = d[base]
        for m in SHAP_MODELS:
            mod = make(m).fit(X, y)
            ex = shap.Explainer(mod, X) if m == "LR" else shap.Explainer(mod)
            sv = np.abs(ex(X).values).mean(axis=0)
            for f, v in zip(base, sv / sv.sum() * 100):
                shaprows.append(dict(target=t, model=m, feature=f, importance_pct=v))

pd.DataFrame(r1).to_csv(f"{OUT_DIR}/1_random_split_rs2.csv", index=False)
pd.DataFrame(r2rows).to_csv(f"{OUT_DIR}/2_grouped_cv_mean_sd.csv", index=False)
pd.DataFrame(negrows).to_csv(f"{OUT_DIR}/3_negative_predictions.csv", index=False)
if shaprows: pd.DataFrame(shaprows).to_csv(f"{OUT_DIR}/4_shap_mean_abs.csv", index=False)
pd.DataFrame(loso).to_csv(f"{OUT_DIR}/6_leave_series_out.csv", index=False)

# (5) Faraday check: current from SEC (I = SEC*V/(U*t)), V = 1.5 L, U = 10 V
d = data["ElC"].copy()
d["I_A"] = d.EnC * 1000 * 1.5e-3 / (10 * d.HRT / 60)
Mw = {1: 26.98, 2: 55.85}; z = {1: 3, 2: 2}                      # Al3+, Fe2+
d["m_theory_g"] = d.I_A * d.HRT * 60 * d.ElM.map(Mw) / (d.ElM.map(z) * 96485)
d["m_measured_g"] = d.y / 100 * d.inf                              # EWL (% of W0) x W0
d["ratio"] = d.m_measured_g / d.m_theory_g
d["series"] = d.ElM.map({1: "Al", 2: "Fe"}) + "-" + d.ElD.astype(str)
d.groupby("series")[["I_A", "m_theory_g", "m_measured_g", "ratio"]].mean().to_csv(f"{OUT_DIR}/5_faraday_check.csv")

# (7) hyperparameters and (8) versions
hp = []
for m in MODELS:
    for k, v in make(m).get_params().items():
        hp.append(dict(model=m, parameter=k, value=str(v)))
pd.DataFrame(hp).to_csv(f"{OUT_DIR}/7_hyperparameters.csv", index=False)
with open(f"{OUT_DIR}/8_versions.txt", "w") as fh:
    fh.write(f"Python {platform.python_version()}\nnumpy {np.__version__}\npandas {pd.__version__}\n"
             f"scikit-learn {sklearn.__version__}\n")
    fh.write(f"xgboost {xgb.__version__}\n" if HAS_XGB else "xgboost not installed\n")
    fh.write(f"shap {shap.__version__}\n" if HAS_SHAP else "shap not installed\n")
    fh.write(f"random seed {SEED}; NREP {NREP}\n")
print("\nDone. Files saved in", OUT_DIR)
