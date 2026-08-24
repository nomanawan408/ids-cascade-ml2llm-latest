"""Does the Isolation Forest add information beyond the Random Forest's own ranking?

Arm F in evaluate.py matched FPR by picking tau_c on the TEST set, which flatters F.
The rigorous question is whether each Arm B operating point lies ABOVE or BELOW the RF's
own ROC curve. Below the curve => threshold tuning alone would have done at least as well,
and the anomaly detector contributes nothing that a free parameter change does not.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import rankdata

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C

va = pd.read_parquet(C.PROC / "scores_val.parquet")
te = pd.read_parquet(C.PROC / "scores_test.parquet")
y = te["y"].to_numpy()
rf_p, if_s = te["rf_proba"].to_numpy(), te["if_score"].to_numpy()

print("=" * 78)
print("RANKING QUALITY on KDDTest+  (threshold-free)")
print("=" * 78)
fused = (rankdata(rf_p) + rankdata(if_s)) / (2 * len(y))
aucs = {"RF alone": roc_auc_score(y, rf_p),
        "IF alone": roc_auc_score(y, if_s),
        "rank-average fusion": roc_auc_score(y, fused)}
for k, v in aucs.items():
    print(f"  ROC-AUC  {k:22s} {v:.4f}")
print(f"\n  fusion vs RF: {aucs['rank-average fusion'] - aucs['RF alone']:+.4f}")

# ---- Are Arm B's operating points above or below the RF ROC curve? -----------------
fpr_c, tpr_c, _ = roc_curve(y, rf_p)
taus = pd.read_json(C.MODELS / "tau_a.json", typ="series")
rf_pos = rf_p >= 0.5

print("\n" + "=" * 78)
print("ARM B vs the RF's OWN ROC CURVE  (the frontier threshold-tuning could reach)")
print("=" * 78)
print(f"{'budget':>7s} {'B TPR':>8s} {'B FPR':>8s} {'RF TPR @same FPR':>18s} {'delta':>9s}  verdict")
recs = []
for b, t in taus.items():
    bp = rf_pos | (if_s > t)
    tp = int((y.astype(bool) & bp).sum()); fp = int((~y.astype(bool) & bp).sum())
    btpr, bfpr = tp / (y == 1).sum(), fp / (y == 0).sum()
    rf_at = float(np.interp(bfpr, fpr_c, tpr_c))
    d = btpr - rf_at
    print(f"{float(b):7.0%} {btpr:8.4f} {bfpr:8.4f} {rf_at:18.4f} {d:+9.4f}  "
          f"{'ABOVE curve' if d > 0 else 'below curve'}")
    recs.append(dict(budget=float(b), B_tpr=btpr, B_fpr=bfpr, RF_tpr_same_fpr=rf_at, delta=d))

# ---- Deployable Arm F: tau_c chosen on VALIDATION, not test ------------------------
print("\n" + "=" * 78)
print("DEPLOYABLE COMPARISON  (tau_c picked on VALIDATION at a matched false-alarm budget)")
print("=" * 78)
val_norm = va.loc[va["y"] == 0, "rf_proba"].to_numpy()
print(f"{'budget':>7s} {'tau_c(val)':>11s} {'RF TPR':>8s} {'RF FPR':>8s}   {'B TPR':>8s} {'B FPR':>8s}   winner")
for r in recs:
    b = r["budget"]
    tau_c = float(np.quantile(val_norm, 1 - b))
    fp_ = rf_p >= tau_c
    tpr_ = (y.astype(bool) & fp_).sum() / (y == 1).sum()
    fpr_ = (~y.astype(bool) & fp_).sum() / (y == 0).sum()
    win = "IF cascade" if r["B_tpr"] > tpr_ and r["B_fpr"] <= fpr_ * 1.05 else (
          "RF threshold" if tpr_ >= r["B_tpr"] and fpr_ <= r["B_fpr"] * 1.05 else "mixed")
    print(f"{b:7.0%} {tau_c:11.4f} {tpr_:8.4f} {fpr_:8.4f}   {r['B_tpr']:8.4f} {r['B_fpr']:8.4f}   {win}")

# ---- Where the RF actually ranks the attacks it misses ----------------------------
print("\n" + "=" * 78)
print("WHY: RF probability distribution over the attacks it MISSES at tau_c=0.5")
print("=" * 78)
fn = te[(y == 1) & ~rf_pos]
print(f"  {'family':8s} {'n':>6s} {'median P(atk)':>14s} {'P>0.01':>8s} {'P>0.1':>8s} {'P=0':>8s}")
for fam in ["DoS", "Probe", "R2L", "U2R"]:
    s = fn[fn["family"] == fam]
    if len(s):
        p = s["rf_proba"]
        print(f"  {fam:8s} {len(s):6d} {p.median():14.4f} {(p > .01).mean():8.1%} "
              f"{(p > .1).mean():8.1%} {(p == 0).mean():8.1%}")

# ---- Complementarity on the FN pile: IF vs what is left for the LLM ---------------
print("\n" + "=" * 78)
print("WHAT REACHES THE LLM  (records the union RF-benign u IF-normal, at 5% budget)")
print("=" * 78)
if_pos5 = if_s > float(taus[0.05])
union_pool = (~rf_pos) | (~if_pos5)
missed_by_both = (y == 1) & ~rf_pos & ~if_pos5
print(f"  LLM input pool (either says benign): {int(union_pool.sum()):,} of {len(y):,} "
      f"({union_pool.mean():.1%} of KDDTest+)")
print(f"  attacks missed by BOTH RF and IF:    {int(missed_by_both.sum()):,}")
mb = te[missed_by_both]
print("    by family: " + "  ".join(
    f"{f}={int((mb['family'] == f).sum())}" for f in ["DoS", "Probe", "R2L", "U2R"]))
print(f"    novel-type: {int(mb['is_novel'].sum()):,} ({mb['is_novel'].mean():.1%})")
print(f"\n  => R2L is {int((mb['family'] == 'R2L').sum()) / len(mb):.0%} of everything both models miss.")
print("     That is the population the LLM stage has to solve to justify itself.")

pd.DataFrame(recs).to_csv(C.RESULTS / "roc_vs_arms.csv", index=False)
