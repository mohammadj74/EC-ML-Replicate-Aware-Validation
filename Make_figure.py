"""
Publication-quality figures for the revised EC machine-learning paper.
Run AFTER all_outputs_for_paper.py (needs its 'paper_outputs' folder) and the six Excel files.
Edit only the CONFIG block. Figures are saved as PNG (300 dpi) and PDF in FIG_DIR.
"""
import os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
warnings.filterwarnings("ignore")
try:
    import xgboost as xgb; HAS_XGB = True
except Exception:
    HAS_XGB = False
try:
    import shap; HAS_SHAP = True
except Exception:
    HAS_SHAP = False

# ----------------------------- CONFIG ---------------------------------------
DATA_DIR = ""                      # folder with the six Excel files (end with / or \\)
RES_DIR = "paper_outputs"          # output folder of all_outputs_for_paper.py
FIG_DIR = "paper_figures"
FILES = {"COD_out": "COD.xlsx", "Dye_out": "color.xlsx", "ElC": "ElC.xlsx",
         "pH_out": "pH.xlsx", "TSS_out": "TSS.xlsx", "Turb_out": "Turbidity.xlsx"}
SEED = 0
# ----------------------------------------------------------------------------
TARGET_LABEL = {"COD_out": "COD$_{out}$ (mg L$^{-1}$)", "Dye_out": "Dye$_{out}$ (mg L$^{-1}$)",
                "ElC": "EWL (%)", "pH_out": "pH$_{out}$", "TSS_out": "TSS$_{out}$ (mg L$^{-1}$)",
                "Turb_out": "Tur$_{out}$ (NTU)"}
TARGET_SHORT = {"COD_out": "COD_out", "Dye_out": "Dye_out", "ElC": "EWL",
                "pH_out": "pH_out", "TSS_out": "TSS_out", "Turb_out": "Tur_out"}
INF_NAME  = {"COD_out": "COD_in (mg/L)", "Dye_out": "Dye_in (mg/L)", "ElC": "W0 (g)",
             "TSS_out": "TSS_in (mg/L)", "Turb_out": "Tur_in (NTU)"}
BASE_NAME = {"HRT": "TT (min)", "ElD": "ED (cm)", "ElM": "EM", "EnC": "SEC (kWh/m3)", "pH_in": "pH_in"}
MODEL_ORDER = ["LR", "RF", "GB", "XGBoost"]
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "figure.dpi": 100,
                     "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"]})
os.makedirs(FIG_DIR, exist_ok=True)
LET = "abcdef"

def save(fig, name):
    fig.savefig(f"{FIG_DIR}/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{FIG_DIR}/{name}.pdf", bbox_inches="tight")
    plt.close(fig); print("saved", name)

def load(t):
    d = pd.read_excel(DATA_DIR + FILES[t])
    n = 6 if t == "pH_out" else 7
    d = d.iloc[:, :n].copy()
    d.columns = ["HRT", "ElD", "ElM", "EnC", "pH_in"] + ([] if t == "pH_out" else ["inf"]) + ["y"]
    return d

def mk(m):
    d = {"LR": LinearRegression(), "RF": RandomForestRegressor(random_state=SEED),
         "GB": GradientBoostingRegressor(random_state=SEED)}
    if HAS_XGB: d["XGBoost"] = xgb.XGBRegressor(random_state=SEED)
    return d[m]

def rename_cols(d, t):
    mp = dict(BASE_NAME); mp["inf"] = INF_NAME.get(t, "")
    return d.rename(columns=mp)

data = {t: load(t) for t in FILES}
r1 = pd.read_csv(f"{RES_DIR}/1_random_split_rs2.csv")
r2 = pd.read_csv(f"{RES_DIR}/2_grouped_cv_mean_sd.csv")
models = [m for m in MODEL_ORDER if m in set(r2.model)]
targets = list(FILES)

# ---------------- Fig A: correlation heatmaps (6 panels) --------------------
fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.6))
for ax, (t, d), L in zip(axes.ravel(), data.items(), LET):
    SHORT_INF = {"COD_out": "COD_in", "Dye_out": "Dye_in", "ElC": "W0", "TSS_out": "TSS_in", "Turb_out": "Tur_in"}
    dd = d.rename(columns={"HRT": "TT", "ElD": "ED", "ElM": "EM", "EnC": "SEC",
                           "inf": SHORT_INF.get(t, "inf"), "y": TARGET_SHORT[t]})
    C = dd.corr().values; names = list(dd.columns); n = len(names)
    M = np.ma.masked_where(np.triu(np.ones((n, n)), 1) > 0, C)
    im = ax.imshow(M, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=90, fontsize=6.5); ax.set_yticklabels(names, fontsize=6.5)
    for i in range(n):
        for j in range(i + 1):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if abs(C[i, j]) > 0.6 else "black")
    ax.set_title(f"({L}) {TARGET_SHORT[t]}", fontsize=8.5, loc="left")
fig.subplots_adjust(right=0.9, wspace=0.45, hspace=0.6)
cax = fig.add_axes([0.92, 0.2, 0.015, 0.6]); fig.colorbar(im, cax=cax, label="Pearson r")
save(fig, "Fig_correlation_heatmaps")

# ---------------- Fig B: random split vs grouped CV (leakage) ----------------
colors = {"random": "#bdbdbd", "grouped": "#2b6cb0"}
fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.2), sharey=True)
for ax, t, L in zip(axes.ravel(), targets, LET):
    x = np.arange(len(models)); w = 0.38
    rr = [r1[(r1.target == t) & (r1.model == m)].R2.values[0] for m in models]
    gg = r2[(r2.target == t) & (r2.inputs == "with_EnC")].set_index("model")
    gm = [gg.loc[m, "R2_mean"] for m in models]; gs = [gg.loc[m, "R2_sd"] for m in models]
    ax.bar(x - w / 2, rr, w, color=colors["random"], label="Random record split (test, n = 18)")
    ax.bar(x + w / 2, gm, w, yerr=gs, capsize=2, color=colors["grouped"],
           label="Condition-grouped CV (mean ± SD)")
    ax.set_xticks(x); ax.set_xticklabels(models); ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(min(-0.1, np.nanmin(np.array(gm) - np.array(gs)) - 0.05), 1.05)
    ax.set_title(f"({L}) {TARGET_SHORT[t]}", loc="left")
    if L in "ad": ax.set_ylabel("R$^2$")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=[0, 0.05, 1, 1])
save(fig, "Fig_random_vs_grouped_R2")

# ---------------- Fig C: grouped-CV summary heatmaps (R2 and CV(RMSE)) -------
g = r2[r2.inputs == "with_EnC"]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
for ax, key, title, cmap, vmin, vmax in [(axes[0], "R2", "(a) R$^2$", "Blues", 0, 1),
                                         (axes[1], "CVRMSE", "(b) CV(RMSE) (%)", "Reds_r", 0, 100)]:
    A = np.array([[g[(g.target == t) & (g.model == m)][key + "_mean"].values[0] for m in models] for t in targets])
    S = np.array([[g[(g.target == t) & (g.model == m)][key + "_sd"].values[0] for m in models] for t in targets])
    im = ax.imshow(A, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(models))); ax.set_xticklabels(models)
    ax.set_yticks(range(len(targets))); ax.set_yticklabels([TARGET_SHORT[t] for t in targets])
    for i in range(len(targets)):
        for j in range(len(models)):
            fmt = f"{A[i, j]:.2f}\n±{S[i, j]:.2f}" if key == "R2" else f"{A[i, j]:.0f}\n±{S[i, j]:.0f}"
            dark = (A[i, j] > 0.6) if key == "R2" else (A[i, j] < 40)
            ax.text(j, i, fmt, ha="center", va="center", fontsize=6.5, color="white" if dark else "black")
    ax.set_title(title, loc="left"); fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout(); save(fig, "Fig_grouped_CV_summary")

# ---------------- Fig D: effect of EnC (with vs without) --------------------
fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0), sharey=True)
for ax, m, L in zip(axes.ravel(), models + [None] * (4 - len(models)), "abcd"):
    if m is None: ax.axis("off"); continue
    x = np.arange(len(targets)); w = 0.38
    a = r2[(r2.model == m) & (r2.inputs == "with_EnC")].set_index("target").loc[targets]
    b = r2[(r2.model == m) & (r2.inputs == "without_EnC")].set_index("target").loc[targets]
    ax.bar(x - w / 2, a.R2_mean, w, yerr=a.R2_sd, capsize=2, color="#2b6cb0", label="With EnC")
    ax.bar(x + w / 2, b.R2_mean, w, yerr=b.R2_sd, capsize=2, color="#f6ad55", label="Without EnC")
    ax.set_xticks(x); ax.set_xticklabels([TARGET_SHORT[t] for t in targets], rotation=35, ha="right")
    ax.axhline(0, color="k", lw=0.6); ax.set_title(f"({L}) {m}", loc="left")
    if L in "ac": ax.set_ylabel("R$^2$ (grouped CV)")
axes[0, 0].legend(frameon=False)
fig.tight_layout(); save(fig, "Fig_with_vs_without_EnC")

# ---------------- Fig E: observed vs predicted (out-of-fold, grouped CV) ----
for m in models:
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.0))
    for ax, t, L in zip(axes.ravel(), targets, LET):
        o = pd.read_csv(f"{RES_DIR}/oof_predictions_{t}.csv")
        y, p = o["y_obs"].values, o[f"with_EnC|{m}"].values
        r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
        ax.scatter(y, p, s=14, alpha=0.8, edgecolor="k", linewidth=0.3, color="#2b6cb0")
        lo, hi = min(y.min(), p.min()), max(y.max(), p.max()); pad = 0.04 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color="#d69e2e", lw=1)
        ax.set_xlabel(f"Observed {TARGET_LABEL[t]}", fontsize=7.5); ax.set_ylabel("Predicted", fontsize=7.5)
        ax.set_title(f"({L}) {TARGET_SHORT[t]}", loc="left")
        ax.text(0.04, 0.93, f"R$^2$ = {r2:.2f}", transform=ax.transAxes, va="top", fontsize=8)
    fig.tight_layout(); save(fig, f"Fig_obs_vs_pred_{m}")

# ---------------- Fig F: Faraday check --------------------------------------
d = data["ElC"].copy()
d["I"] = d.EnC * 1000 * 1.5e-3 / (10 * d.HRT / 60)
Mw = {1: 26.98, 2: 55.85}; z = {1: 3, 2: 2}
d["mth"] = d.I * d.HRT * 60 * d.ElM.map(Mw) / (d.ElM.map(z) * 96485)
d["mex"] = d.y / 100 * d.inf
d["ser"] = d.ElM.map({1: "Al", 2: "Fe"}) + "-" + d.ElD.astype(str)
fig, ax = plt.subplots(figsize=(3.6, 3.4))
for s, c in zip(sorted(d.ser.unique()), ["#2b6cb0", "#63b3ed", "#90cdf4", "#c53030", "#f56565", "#feb2b2"]):
    q = d[d.ser == s]; ax.scatter(q.mth, q.mex, s=14, color=c, edgecolor="k", linewidth=0.3, label=s)
lim = [0.03, max(d.mth.max(), d.mex.max()) * 1.3]
ax.plot(lim, lim, "k--", lw=1); ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Theoretical mass loss, Faraday (g)"); ax.set_ylabel("Measured mass loss (g)")
ax.legend(frameon=False, ncol=2, fontsize=7); fig.tight_layout(); save(fig, "Fig_Faraday_check")

# ---------------- Fig G: SHAP summary plots (GB and XGBoost) -----------------
if HAS_SHAP:
    from shap.plots import colors as shap_colors
    for m in [x for x in ["GB", "XGBoost"] if x in models]:
        fig, axes = plt.subplots(2, 3, figsize=(7.6, 6.0))
        for ax, t, L in zip(axes.ravel(), targets, LET):
            d = data[t]; X = rename_cols(d.drop(columns="y"), t); y = d.y.values
            mod = mk(m).fit(X.values, y)
            sv = shap.Explainer(mod, X)(X)
            plt.sca(ax)
            shap.summary_plot(sv.values, X, show=False, plot_size=None, color_bar=False, max_display=6)
            ax.set_title(f"({L}) {TARGET_SHORT[t]}", loc="left", fontsize=9)
            ax.set_xlabel("SHAP value", fontsize=8); ax.tick_params(labelsize=7)
        cmap = shap_colors.red_blue
        sm = ScalarMappable(norm=Normalize(0, 1), cmap=cmap); sm.set_array([])
        fig.subplots_adjust(right=0.9, wspace=0.95, hspace=0.45)
        cax = fig.add_axes([0.93, 0.25, 0.015, 0.5]); cb = fig.colorbar(sm, cax=cax)
        cb.set_ticks([0, 1]); cb.set_ticklabels(["Low", "High"]); cb.set_label("Feature value")
        save(fig, f"Fig_SHAP_{m}")
else:
    print("shap not installed: SHAP figures skipped (pip install shap)")

# ---------------- Fig H: permutation importance + PDP/ICE (GB) ---------------
pi_rows = []
for t in ["ElC", "pH_out"]:
    d = data[t]; X = rename_cols(d.drop(columns="y"), t).astype(float); y = d.y.values
    mod = mk("GB").fit(X.values, y)
    pi = permutation_importance(mod, X.values, y, n_repeats=30, random_state=SEED)
    for f, a, b in zip(X.columns, pi.importances_mean, pi.importances_std):
        pi_rows.append(dict(target=t, feature=f, mean=a, sd=b))
    top = list(pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False).index[:3])
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=True)
    PartialDependenceDisplay.from_estimator(mod, X, top, kind="both", ax=ax, subsample=60,
                                            random_state=SEED, ice_lines_kw={"alpha": 0.25, "color": "#63b3ed"},
                                            pd_line_kw={"color": "#c53030", "lw": 2})
    for a_, L in zip(ax, "abc"): a_.set_title(f"({L})", loc="left")
    ax[0].set_ylabel(TARGET_LABEL[t]); fig.tight_layout(); save(fig, f"Fig_PDP_ICE_{t}_GB")
pd.DataFrame(pi_rows).to_csv(f"{FIG_DIR}/permutation_importance_GB.csv", index=False)
print("\nAll figures saved in", FIG_DIR)