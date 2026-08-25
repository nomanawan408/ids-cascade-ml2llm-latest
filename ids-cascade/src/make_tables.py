#!/usr/bin/env python3
"""Emit the appendix tables as CSV from the stored score vectors.

Nothing here re-runs a model or an API call: every table is derived offline from
rf_proba, if_score and p_attack in data/processed/llm_test.parquet.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

d = pd.read_parquet(C.PROC / "llm_test.parquet")
d["p_attack"] = d["p_attack"].fillna(0.0)
va = pd.read_parquet(C.PROC / "scores_val.parquet")
y = d["y"].to_numpy().astype(bool)
rf, iff, lp = d["rf_proba"].to_numpy(), d["if_score"].to_numpy(), d["p_attack"].to_numpy()
FAM = ["DoS", "Probe", "R2L", "U2R"]


def met(pred):
    pred = np.asarray(pred).astype(bool)
    tp = int((y & pred).sum()); fp = int((~y & pred).sum())
    tn = int((~y & ~pred).sum()); fn = int((y & ~pred).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    tpr = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * tpr / (prec + tpr) if prec + tpr else 0.0
    return dict(TP=tp, FP=fp, TN=tn, FN=fn, Accuracy=(tp + tn) / len(y),
                Precision=prec, TPR=tpr, FPR=fp / (fp + tn), F1=f1)


def sweep(score, thresholds, name):
    rows = []
    for t in thresholds:
        p = score >= t if name == "rf" else score >= t
        m = met(p)
        rows.append({"Threshold": t, **{k: round(v, 4) if isinstance(v, float) else v
                                        for k, v in m.items()}})
    return pd.DataFrame(rows)


# ---- Table 1: Random Forest threshold sweep -------------------------------------
t_rf = [0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05, 0.02, 0.01]
tab_rf = sweep(rf, t_rf, "rf")

# ---- Table 2: language-model threshold sweep ------------------------------------
t_llm = [0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.15, 0.10, 0.07, 0.05, 0.03, 0.02]
tab_llm = sweep(lp, t_llm, "llm")

# ---- Table 3: per-family recall, nine arms x four budgets -----------------------
vnorm = va.loc[va["y"] == 0, "if_score"].to_numpy()
taus = {b: float(np.quantile(vnorm, 1 - b)) for b in C.FALSE_ALARM_BUDGETS}
rf_pos, llm_pos = rf >= 0.5, lp >= 0.5
nrm = np.sort(rf[~y])
rows = []
for b, ta in taus.items():
    if_pos = iff > ta
    D = rf_pos | if_pos | llm_pos
    k = int(round(met(D)["FPR"] * (~y).sum()))
    tau_f = float(nrm[-k]) if 0 < k <= len(nrm) else 0.0
    arms = [("A", "RF", rf_pos), ("E", "IF", if_pos), ("G", "LLM", llm_pos),
            ("B", "RF u IF", rf_pos | if_pos), ("C", "RF u LLM", rf_pos | llm_pos),
            ("H", "IF u LLM", if_pos | llm_pos), ("D", "RF u IF u LLM", D),
            ("V", "2-of-3 vote",
             (rf_pos.astype(int) + if_pos.astype(int) + llm_pos.astype(int)) >= 2),
            ("F", f"RF at {tau_f:.3f}", rf >= tau_f)]
    for code, label, p in arms:
        m = met(p)
        a = d[y].copy(); a["hit"] = np.asarray(p)[y]
        rows.append({
            "Budget": f"{b:.0%}", "Arm": code, "Configuration": label,
            **{f: round(float(a.loc[a["family"] == f, "hit"].mean()), 4) for f in FAM},
            "Seen": round(float(a.loc[~a["is_novel"], "hit"].mean()), 4),
            "Novel": round(float(a.loc[a["is_novel"], "hit"].mean()), 4),
            "TPR": round(m["TPR"], 4), "FPR": round(m["FPR"], 4),
            "Accuracy": round(m["Accuracy"], 4)})
tab_fam = pd.DataFrame(rows)

# ---- Table 4: calibration bins ---------------------------------------------------
edges = [0, .02, .05, .1, .2, .3, .5, .7, .9, 1.01]
lbl = ["0.00-0.02", "0.02-0.05", "0.05-0.10", "0.10-0.20", "0.20-0.30",
       "0.30-0.50", "0.50-0.70", "0.70-0.90", "0.90-1.00"]
d["bin"] = pd.cut(d["p_attack"], edges, right=False, labels=lbl)
g = d.groupby("bin", observed=True).agg(Records=("y", "size"),
                                        Mean_stated=("p_attack", "mean"),
                                        Observed=("y", "mean")).reset_index()
g["Gap"] = g["Observed"] - g["Mean_stated"]
g["Share"] = g["Records"] / len(d)
tab_cal = g.round(4)
ece = float((g["Records"] / g["Records"].sum() * g["Gap"].abs()).sum())

for name, t in [("table_sweep_rf", tab_rf), ("table_sweep_llm", tab_llm),
                ("table_family_by_budget", tab_fam), ("table_calibration", tab_cal)]:
    t.to_csv(C.RESULTS / f"{name}.csv", index=False)
    print(f"  {name}.csv  ({len(t)} rows)")
print(f"\n  tau_a per budget: " + "  ".join(f"{b:.0%}={t:.4f}" for b, t in taus.items()))
print(f"  ECE = {ece:.4f}")
