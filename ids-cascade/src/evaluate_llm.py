"""Phase 6-7 — all seven arms, vote rules, calibration, complementarity, significance.

Everything here is computed OFFLINE from three saved score vectors (rf_proba, if_score,
p_attack). No API calls. Because each cascade stage can only ADD alerts, every arm is a
union of positive sets and detection accuracy is independent of cascade order.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C

TAU_L_DEFAULT = 0.5


def m(y, pred):
    y = np.asarray(y).astype(bool); p = np.asarray(pred).astype(bool)
    tp = int((y & p).sum()); fn = int((y & ~p).sum())
    fp = int((~y & p).sum()); tn = int((~y & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    tpr = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    f1 = 2 * prec * tpr / (prec + tpr) if prec + tpr else 0.0
    return dict(acc=(tp + tn) / len(y), prec=prec, tpr=tpr, fpr=fpr, f1=f1,
                tp=tp, fp=fp, tn=tn, fn=fn)


def mcnemar(y, pred_a, pred_b):
    """Paired test on per-record correctness. Returns (b, c, p-value)."""
    ca = np.asarray(pred_a).astype(bool) == np.asarray(y).astype(bool)
    cb = np.asarray(pred_b).astype(bool) == np.asarray(y).astype(bool)
    b = int((ca & ~cb).sum()); c = int((~ca & cb).sum())
    if b + c == 0:
        return b, c, 1.0
    return b, c, binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue


def breakdown(d, pred, label):
    d = d.copy(); d["p"] = np.asarray(pred).astype(bool)
    a = d[d["y"] == 1]
    parts = [f"{f}={a.loc[a['family'] == f, 'p'].mean():.3f}"
             for f in ["DoS", "Probe", "R2L", "U2R"] if (a["family"] == f).any()]
    print(f"    {label:28s} " + "  ".join(parts) +
          f"   | seen={a.loc[~a['is_novel'], 'p'].mean():.3f}"
          f"  NOVEL={a.loc[a['is_novel'], 'p'].mean():.3f}")


def main():
    d = pd.read_parquet(C.PROC / "llm_test.parquet")
    taus = pd.read_json(C.MODELS / "tau_a.json", typ="series")
    ok = d["llm_ok"].fillna(False).to_numpy()
    print(f"records {len(d):,} | LLM parsed {ok.sum():,} ({ok.mean():.2%})")
    if ok.mean() < 1.0:
        print(f"  NOTE: {int((~ok).sum())} unparsed records treated as p_attack=0 (benign)")
    d["p_attack"] = d["p_attack"].fillna(0.0)

    y = d["y"].to_numpy()
    rf_pos = d["rf_proba"].to_numpy() >= 0.5
    if_pos = d["if_score"].to_numpy() > float(taus[0.05])
    llm_p = d["p_attack"].to_numpy()

    # ---------------- ranking quality ----------------
    print("\n" + "=" * 84)
    print("RANKING QUALITY (threshold-free)")
    print("=" * 84)
    for name, s in [("RF", d["rf_proba"]), ("IF", d["if_score"]), ("LLM", d["p_attack"])]:
        print(f"  ROC-AUC  {name:4s} {roc_auc_score(y, s):.4f}")

    # ---------------- tau_l sweep ----------------
    print("\n" + "=" * 84)
    print("LLM THRESHOLD SWEEP (tau_l) — the pilot's FA=0.00 rested on 15 normals;")
    print("this is the real answer over 9,711")
    print("=" * 84)
    print(f"{'tau_l':>6s} {'TPR':>8s} {'FPR':>8s} {'new FP':>8s} {'F1':>8s}   "
          f"{'R2L rec':>8s} {'NOVEL rec':>10s}")
    for t in [0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02]:
        p = llm_p >= t
        r = m(y, p)
        r2l = p[(y == 1) & (d["family"] == "R2L")].mean()
        nov = p[(y == 1) & d["is_novel"]].mean()
        print(f"{t:6.2f} {r['tpr']:8.4f} {r['fpr']:8.4f} {r['fp']:8d} {r['f1']:8.4f}   "
              f"{r2l:8.3f} {nov:10.3f}")

    # ---------------- the seven arms ----------------
    llm_pos = llm_p >= TAU_L_DEFAULT
    arms = {
        "A: RF": rf_pos,
        "E: IF": if_pos,
        "G: LLM": llm_pos,
        "B: RF u IF": rf_pos | if_pos,
        "C: RF u LLM": rf_pos | llm_pos,
        "H: IF u LLM": if_pos | llm_pos,
        "D: RF u IF u LLM": rf_pos | if_pos | llm_pos,
        "V: 2-of-3 vote": (rf_pos.astype(int) + if_pos.astype(int) + llm_pos.astype(int)) >= 2,
    }
    # Arm F: RF threshold lowered to match D's FPR
    normal_proba = np.sort(d.loc[y == 0, "rf_proba"].to_numpy())
    k = int(round(m(y, arms["D: RF u IF u LLM"])["fpr"] * (y == 0).sum()))
    tau_f = normal_proba[-k] if 0 < k <= len(normal_proba) else 0.0
    arms[f"F: RF@{tau_f:.3f} (FPR=D)"] = d["rf_proba"].to_numpy() >= tau_f

    print("\n" + "=" * 84)
    print(f"ARMS  (tau_c=0.5, tau_a=5% budget, tau_l={TAU_L_DEFAULT})")
    print("=" * 84)
    rows = []
    for name, p in arms.items():
        r = m(y, p); rows.append({"arm": name, **r})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n  per-family / seen-vs-novel recall")
    for name, p in arms.items():
        breakdown(d, p, name)

    # ---------------- significance ----------------
    print("\n" + "=" * 84)
    print("McNEMAR (paired, on per-record correctness)")
    print("=" * 84)
    for a, b in [("A: RF", "B: RF u IF"), ("A: RF", "C: RF u LLM"),
                 ("B: RF u IF", "D: RF u IF u LLM"),
                 ("D: RF u IF u LLM", f"F: RF@{tau_f:.3f} (FPR=D)"),
                 ("A: RF", "V: 2-of-3 vote")]:
        bb, cc, pv = mcnemar(y, arms[a], arms[b])
        better = b if cc > bb else a
        print(f"  {a:20s} vs {b:26s} b={bb:5d} c={cc:5d} p={pv:.3g}  "
              f"-> {better if pv < 0.05 else 'no sig. difference'}")

    # ---------------- complementarity ----------------
    print("\n" + "=" * 84)
    print("COMPLEMENTARITY over the RF's false negatives — the central table")
    print("=" * 84)
    fn = (y == 1) & ~rf_pos
    sub = d[fn].copy()
    sub["if_c"] = if_pos[fn]; sub["llm_c"] = llm_pos[fn]
    tab = pd.crosstab(sub["if_c"], sub["llm_c"], margins=True)
    tab.index = [f"IF={i}" for i in tab.index]; tab.columns = [f"LLM={c}" for c in tab.columns]
    print(f"  RF false negatives: {int(fn.sum()):,}\n")
    print(tab.to_string())
    only_llm = int((~sub["if_c"] & sub["llm_c"]).sum())
    print(f"\n  LLM-only recoveries: {only_llm:,}  <- the sole justification for stage 3")
    if only_llm:
        s = sub[~sub["if_c"] & sub["llm_c"]]
        print("    by family: " + "  ".join(
            f"{f}={int((s['family'] == f).sum())}" for f in ["DoS", "Probe", "R2L", "U2R"]))
        print(f"    novel-type: {int(s['is_novel'].sum())} ({s['is_novel'].mean():.1%})")

    for lbl, msk in [("seen types", ~sub["is_novel"]), ("NOVEL types", sub["is_novel"])]:
        s = sub[msk]
        if len(s):
            print(f"\n  {lbl} (n={len(s):,}): IF-only={int((s['if_c'] & ~s['llm_c']).sum()):,}  "
                  f"LLM-only={int((~s['if_c'] & s['llm_c']).sum()):,}  "
                  f"both={int((s['if_c'] & s['llm_c']).sum()):,}  "
                  f"neither={int((~s['if_c'] & ~s['llm_c']).sum()):,}")

    # ---------------- calibration ----------------
    print("\n" + "=" * 84)
    print("CALIBRATION of LLM p_attack")
    print("=" * 84)
    bins = [0, .02, .05, .1, .2, .3, .5, .7, .9, 1.01]
    d["_b"] = pd.cut(d["p_attack"], bins, right=False)
    cal = d.groupby("_b", observed=True).agg(
        n=("y", "size"), mean_p=("p_attack", "mean"), actual=("y", "mean"))
    cal["gap"] = cal["actual"] - cal["mean_p"]
    print(cal.to_string(float_format=lambda v: f"{v:.4f}"))
    ece = (cal["n"] / cal["n"].sum() * cal["gap"].abs()).sum()
    print(f"\n  ECE = {ece:.4f}")

    pd.DataFrame(rows).to_csv(C.RESULTS / "arms_all.csv", index=False)
    print("\nsaved -> results/arms_all.csv")


if __name__ == "__main__":
    main()
