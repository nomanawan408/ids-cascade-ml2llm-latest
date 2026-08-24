"""Phase 2-3 — Stage 1 (Random Forest) and Stage 2 (Isolation Forest).

Stage 2 is trained on NORMAL records only. This is the property that makes it complementary
rather than a redundant second classifier: it never needs to have seen an attack, which is
exactly what the 17 novel attack types in KDDTest+ demand. Asserted below.
"""
import sys
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, IsolationForest

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C


def load(name):
    return np.load(C.PROC / f"X_{name}.npy"), pd.read_parquet(C.PROC / f"meta_{name}.parquet")


def main() -> None:
    Xtr, mtr = load("train")
    Xva, mva = load("val")
    Xte, mte = load("test")

    # ---- Stage 1: Random Forest (supervised, binary) --------------------------------
    rf = RandomForestClassifier(
        n_estimators=300, n_jobs=-1, random_state=C.RANDOM_STATE,
    )
    t0 = time.time()
    rf.fit(Xtr, mtr["y"].to_numpy())
    rf_train_s = time.time() - t0

    # ---- Stage 2: Isolation Forest (unsupervised, NORMAL-ONLY training) --------------
    normal_mask = mtr["y"].to_numpy() == 0
    Xtr_normal = Xtr[normal_mask]
    assert mtr.loc[normal_mask, "y"].sum() == 0, "IF training set contains attacks"
    assert len(Xtr_normal) == int((~mtr['y'].astype(bool)).sum())

    iso = IsolationForest(
        n_estimators=200, max_samples=256, contamination="auto",
        random_state=C.RANDOM_STATE, n_jobs=-1,
    )
    t0 = time.time()
    iso.fit(Xtr_normal)
    if_train_s = time.time() - t0

    print(f"RF trained on {len(Xtr):,} records ({rf_train_s:.1f}s)")
    print(f"IF trained on {len(Xtr_normal):,} NORMAL-only records ({if_train_s:.1f}s)")

    # ---- Score vectors: everything downstream is computed from these -----------------
    # rf_proba: P(attack).  if_score: higher = more anomalous (sklearn's score_samples is
    # higher = more normal, so negate).
    scores = {}
    for name, X, m in [("val", Xva, mva), ("test", Xte, mte)]:
        t0 = time.time()
        rf_proba = rf.predict_proba(X)[:, 1]
        rf_infer = time.time() - t0
        t0 = time.time()
        if_score = -iso.score_samples(X)
        if_infer = time.time() - t0
        out = m.copy()
        out["rf_proba"] = rf_proba
        out["if_score"] = if_score
        out.to_parquet(C.PROC / f"scores_{name}.parquet")
        scores[name] = out
        print(f"  {name:5s} scored  rf={rf_infer:.2f}s  if={if_infer:.2f}s")

    joblib.dump(rf, C.MODELS / "rf.pkl")
    joblib.dump(iso, C.MODELS / "isolation_forest.pkl")

    # ---- Immediate leakage gate -----------------------------------------------------
    te = scores["test"]
    acc = ((te["rf_proba"] >= 0.5).astype(int) == te["y"]).mean()
    print(f"\nRF accuracy on KDDTest+ @0.5 = {acc:.4f}")
    if acc > 0.95:
        raise SystemExit(
            f"STOP: {acc:.4f} on KDDTest+ is implausibly high (expected 0.77-0.82). "
            "Something is leaking - check that `difficulty` was dropped and that the "
            "official split was not re-shuffled."
        )
    print("leakage gate passed (expected range 0.77-0.82)")


if __name__ == "__main__":
    main()
