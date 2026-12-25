"""
Replicate ceiling for each target (supports Section 3.2 of the paper).
For every record, the 'prediction' is the mean of the OTHER two replicates of the same condition.
R2_ceiling = R2 of this predictor; 'within_share' = share of the total variance that lies within conditions.
Run in the folder with the six Excel files (or edit DATA_DIR). Output: replicate_ceiling.csv
"""
import glob, os
import numpy as np, pandas as pd

DATA_DIR = ""
FILES = {"COD_out": "COD", "Dye_out": "color", "EWL": "ElC", "pH_out": "pH", "TSS_out": "TSS", "Tur_out": "Turbidity"}

def find_file(prefix):
    hits = [f for f in glob.glob(DATA_DIR + prefix + "*.xlsx") if "~$" not in f]
    exact = [f for f in hits if os.path.basename(f).split(".")[0] == prefix]
    return sorted(exact or hits, key=len)[0]

rows = []
for t, prefix in FILES.items():
    d = pd.read_excel(find_file(prefix))
    n = 6 if t == "pH_out" else 7
    d = d.iloc[:, :n].copy()
    d.columns = ["TT", "ED", "EM", "SEC", "pH_in"] + ([] if t == "pH_out" else ["inf"]) + ["y"]
    d["cond"] = d.EM.astype(str) + "_" + d.ED.astype(str) + "_" + d.TT.astype(str)
    s = d.groupby("cond").y.transform("sum"); k = d.groupby("cond").y.transform("count")
    other_mean = (s - d.y) / (k - 1)
    ss_tot = np.sum((d.y - d.y.mean()) ** 2)
    r2 = 1 - np.sum((d.y - other_mean) ** 2) / ss_tot
    within = np.sum((d.y - d.groupby("cond").y.transform("mean")) ** 2) / ss_tot
    rows.append(dict(target=t, R2_ceiling=round(r2, 3), within_condition_variance_share=round(within, 3)))
out = pd.DataFrame(rows); print(out.to_string(index=False)); out.to_csv("replicate_ceiling.csv", index=False)