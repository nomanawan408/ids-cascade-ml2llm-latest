"""Phase 4 — Arms A / B / E / F on the untouched KDDTest+.

Thresholds are selected on VALIDATION only:
  tau_c : RF probability cut (default 0.5, plus a sweep)
  tau_a : IF score cut, derived from a false-alarm BUDGET on validation NORMAL records.
          Budgeting on normals (rather than tuning recall on validation attacks) is deliberate:
          validation contains only attack types that also appear in training, so recall tuned
          there would not transfer to the 17 novel types in KDDTest+.
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C

pd.set_option("display.width", 200)


def confusion(y, pred):
    y = np.asarray(y).astype(bool); pred = np.asarray(pred).astype(bool)
    tp = int((y & pred).sum()); fn = int((y & ~pred).sum())
    fp = int((~y & pred).sum()); tn = int((~y & ~pred).sum())
    return tp, fp, tn, fn


def metrics(y, pred):
    tp, fp, tn, fn = confusion(y, pred)
    prec = tp / (tp + fp) if tp + fp else 0.0
    tpr = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    f1 = 2 * prec * tpr / (prec + tpr) if prec + tpr else 0.0
    return dict(acc=(tp + tn) / len(y), prec=prec, tpr=tpr, fpr=fpr, f1=f1,
                tp=tp, fp=fp, tn=tn, fn=fn)


def row(name, y, pred):
    m = metrics(y, pred)
    return {"arm": name, **{k: m[k] for k in
            ("acc", "prec", "tpr", "fpr", "f1", "tp", "fp", "tn", "fn")}}


def breakdown(meta, pred, title):
    """Per-family recall and seen-vs-novel recall for one decision vector."""
    d = meta.copy(); d["pred"] = np.asarray(pred).astype(bool)
    att = d[d["y"] == 1]
    print(f"\n  {title}")
    print(f"    {'family':8s} {'n':>6s} {'detected':>9s} {'recall':>8s}")
    for fam in ["DoS", "Probe", "R2L", "U2R"]:
        s = att[att["family"] == fam]
        if len(s):
            print(f"    {fam:8s} {len(s):6d} {int(s['pred'].sum()):9d} {s['pred'].mean():8.3f}")
    for lbl, s in [("seen", att[~att["is_novel"]]), ("NOVEL", att[att["is_novel"]])]:
        print(f"    {lbl:8s} {len(s):6d} {int(s['pred'].sum()):9d} {s['pred'].mean():8.3f}")


def main() -> None:
    va = pd.read_parquet(C.PROC / "scores_val.parquet")
    te = pd.read_parquet(C.PROC / "scores_test.parquet")
    y = te["y"].to_numpy()

    # ---- tau_a from the false-alarm budget on VALIDATION normals --------------------
    val_normal_scores = va.loc[va["y"] == 0, "if_score"].to_numpy()
    taus = {b: float(np.quantile(val_normal_scores, 1 - b)) for b in C.FALSE_ALARM_BUDGETS}

    print("=" * 78)
    print("tau_a selection  (quantiles of IF score over VALIDATION normals)")
    print("=" * 78)
    print(f"{'budget':>7s} {'tau_a':>9s} {'val normals flagged':>21s} {'test flagged':>14s}")
    for b, t in taus.items():
        vf = (val_normal_scores > t).mean()
        tf = (te["if_score"] > t).mean()
        print(f"{b:7.0%} {t:9.4f} {vf:21.3%} {tf:14.1%}")

    rf_pos = te["rf_proba"].to_numpy() >= 0.5

    # ---- Arm A: Random Forest alone -------------------------------------------------
    print("\n" + "=" * 78)
    print("ARM A - Random Forest alone (tau_c = 0.5)")
    print("=" * 78)
    a = metrics(y, rf_pos)
    print(f"  accuracy {a['acc']:.4f}   precision {a['prec']:.4f}   recall/TPR {a['tpr']:.4f}"
          f"   FPR {a['fpr']:.4f}   F1 {a['f1']:.4f}")
    print(f"  TP {a['tp']:5d}   FP {a['fp']:5d}   TN {a['tn']:5d}   FN {a['fn']:5d}")
    breakdown(te, rf_pos, "Arm A recall breakdown")

    # ---- The false-negative pile: raw material for stages 2 and 3 -------------------
    fn_mask = (y == 1) & ~rf_pos
    fnp = te[fn_mask]
    print(f"\n  RF false negatives: {len(fnp):,} "
          f"({len(fnp) / (y == 1).sum():.1%} of all attacks)")
    print(f"    by family: " + "  ".join(
        f"{f}={int((fnp['family'] == f).sum())}" for f in ["DoS", "Probe", "R2L", "U2R"]))
    print(f"    novel-type: {int(fnp['is_novel'].sum()):,} "
          f"({fnp['is_novel'].mean():.1%} of the FN pile)")

    # ---- Arms B / E / F at each budget ----------------------------------------------
    rows = [row("A: RF alone", y, rf_pos)]
    print("\n" + "=" * 78)
    print("ARM B - RF u IF   |   ARM E - IF alone   |   ARM F - RF threshold matched to B's FPR")
    print("=" * 78)

    rf_proba = te["rf_proba"].to_numpy()
    normal_proba = np.sort(rf_proba[y == 0])

    for b, t in taus.items():
        if_pos = te["if_score"].to_numpy() > t
        b_pos = rf_pos | if_pos

        mb, me = metrics(y, b_pos), metrics(y, if_pos)
        rows += [row(f"E: IF alone @{b:.0%}", y, if_pos),
                 row(f"B: RF u IF @{b:.0%}", y, b_pos)]

        # Arm F: lower tau_c until RF alone reaches Arm B's FPR, then compare TPR.
        k = int(round(mb["fpr"] * (y == 0).sum()))
        tau_f = normal_proba[-k] if 0 < k <= len(normal_proba) else 0.0
        f_pos = rf_proba >= tau_f
        mf = metrics(y, f_pos)
        rows.append(row(f"F: RF @tau={tau_f:.3f} (FPR-matched to B@{b:.0%})", y, f_pos))

        print(f"\n  budget {b:.0%}  (tau_a={t:.4f})")
        print(f"    E  IF alone   TPR {me['tpr']:.4f}  FPR {me['fpr']:.4f}  F1 {me['f1']:.4f}")
        print(f"    B  RF u IF    TPR {mb['tpr']:.4f}  FPR {mb['fpr']:.4f}  F1 {mb['f1']:.4f}"
              f"   | vs A: dTPR {mb['tpr'] - a['tpr']:+.4f}  dFPR {mb['fpr'] - a['fpr']:+.4f}")
        print(f"    F  RF @{tau_f:.3f}  TPR {mf['tpr']:.4f}  FPR {mf['fpr']:.4f}  F1 {mf['f1']:.4f}"
              f"   <- same FPR, RF only")
        verdict = "IF BEATS threshold-lowering" if mb["tpr"] > mf["tpr"] else "IF LOSES to threshold-lowering"
        print(f"    => at equal FPR: B TPR {mb['tpr']:.4f} vs F TPR {mf['tpr']:.4f}  ** {verdict} **")

    # ---- Detail at the 5% operating point -------------------------------------------
    t5 = taus[0.05]
    if_pos5 = te["if_score"].to_numpy() > t5
    breakdown(te, if_pos5, "Arm E (IF alone @5% budget) recall breakdown")
    breakdown(te, rf_pos | if_pos5, "Arm B (RF u IF @5% budget) recall breakdown")

    rec = te[fn_mask].copy()
    rec["if_catches"] = if_pos5[fn_mask]
    print(f"\n  Of the {len(rec):,} RF false negatives, IF@5% recovers "
          f"{int(rec['if_catches'].sum()):,} ({rec['if_catches'].mean():.1%})")
    print("    recovery by family: " + "  ".join(
        f"{f}={rec.loc[rec['family'] == f, 'if_catches'].mean():.1%}"
        for f in ["DoS", "Probe", "R2L", "U2R"] if (rec["family"] == f).any()))
    print(f"    recovery seen={rec.loc[~rec['is_novel'], 'if_catches'].mean():.1%}  "
          f"NOVEL={rec.loc[rec['is_novel'], 'if_catches'].mean():.1%}")

    C.RESULTS.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS / "arms_ml.csv", index=False)

    # Per-record decisions, so the LLM stage and every later arm are computed offline.
    dec = te[["attack_type", "family", "y", "is_novel", "rf_proba", "if_score"]].copy()
    dec["rf_pos"] = rf_pos
    for b, t in taus.items():
        dec[f"if_pos_{int(b * 100)}"] = te["if_score"].to_numpy() > t
    dec.to_parquet(C.PROC / "decisions_test.parquet")
    pd.Series(taus).to_json(C.MODELS / "tau_a.json")

    print("\n" + "=" * 78)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nsaved -> results/arms_ml.csv, data/processed/decisions_test.parquet, models/tau_a.json")


if __name__ == "__main__":
    main()
