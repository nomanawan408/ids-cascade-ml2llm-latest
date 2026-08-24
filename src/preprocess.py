"""Phase 1 — load the OFFICIAL NSL-KDD split, clean, encode, persist.

Split discipline enforced here:
  KDDTrain+  -> train (80%) + validation (20%), stratified on attack family
  KDDTest+   -> test, untouched, never split, never used to fit anything
The encoder is fit on the 80% training portion ONLY.
"""
import json
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(C.RAW / f"{name}.txt", header=None, names=C.COLUMNS)
    expected = C.EXPECTED_ROWS.get(name)
    if expected is not None:
        assert len(df) == expected, f"{name}: got {len(df)} rows, expected {expected}"
    return df


def add_labels(df: pd.DataFrame, train_types: set | None) -> pd.DataFrame:
    df = df.copy()
    df["attack_type"] = df["label"]
    unknown = set(df["attack_type"]) - set(C.ATTACK_FAMILY)
    assert not unknown, f"attack types missing from ATTACK_FAMILY map: {sorted(unknown)}"
    df["family"] = df["attack_type"].map(C.ATTACK_FAMILY)
    df["y"] = (df["attack_type"] != "normal").astype(np.int8)
    # A record is "novel" if its attack type never appears in KDDTrain+.
    df["is_novel"] = (
        False if train_types is None
        else (~df["attack_type"].isin(train_types)) & (df["attack_type"] != "normal")
    )
    return df


def main() -> None:
    C.PROC.mkdir(parents=True, exist_ok=True)
    C.MODELS.mkdir(parents=True, exist_ok=True)

    train_raw = load_split("KDDTrain+")
    test_raw = load_split("KDDTest+")
    train_types = set(train_raw["label"].unique())

    train_raw = add_labels(train_raw, None)
    test_raw = add_labels(test_raw, train_types)

    # --- Integrity gates -------------------------------------------------------------
    got = test_raw["family"].value_counts().to_dict()
    assert got == C.EXPECTED_TEST_FAMILY, (
        f"KDDTest+ family counts {got} != canonical {C.EXPECTED_TEST_FAMILY}. "
        "The httptunnel/snmpgetattack assignment in ATTACK_FAMILY is wrong."
    )
    assert train_raw["num_outbound_cmds"].nunique() == 1, "num_outbound_cmds is not constant"

    print(f"train types: {len(train_types) - 1} attacks | test types: "
          f"{test_raw['attack_type'].nunique() - 1} attacks")
    print(f"novel-type records in KDDTest+: {int(test_raw['is_novel'].sum())} "
          f"({test_raw['is_novel'].sum() / (test_raw['y'] == 1).sum():.1%} of attacks)")

    # --- Feature matrix --------------------------------------------------------------
    feat_cols = [c for c in C.COLUMNS if c not in C.DROP_COLUMNS + ["label"]]
    numeric = [c for c in feat_cols if c not in C.CATEGORICAL]
    assert "difficulty" not in feat_cols and "num_outbound_cmds" not in feat_cols

    meta_cols = ["attack_type", "family", "y", "is_novel"]

    # 80/20 stratified on family so rare U2R/R2L survive into validation.
    tr, va = train_test_split(
        train_raw, test_size=C.VAL_FRACTION, random_state=C.RANDOM_STATE,
        stratify=train_raw["family"],
    )

    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    enc.fit(tr[C.CATEGORICAL])                     # fit on the 80% TRAINING portion only
    cat_names = list(enc.get_feature_names_out(C.CATEGORICAL))
    feature_names = numeric + cat_names

    def build(df: pd.DataFrame) -> np.ndarray:
        return np.hstack([
            df[numeric].to_numpy(dtype=np.float32),
            enc.transform(df[C.CATEGORICAL]),
        ])

    for name, df in [("train", tr), ("val", va), ("test", test_raw)]:
        X = build(df)
        assert X.shape[1] == len(feature_names)
        assert np.isfinite(X).all(), f"{name}: non-finite values in feature matrix"
        np.save(C.PROC / f"X_{name}.npy", X)
        df[meta_cols].reset_index(drop=True).to_parquet(C.PROC / f"meta_{name}.parquet")
        n_att = int((df["y"] == 1).sum())
        print(f"{name:6s} X={X.shape}  normal={len(df) - n_att:6d}  attack={n_att:6d}")

    joblib.dump(enc, C.MODELS / "encoder.pkl")
    (C.MODELS / "feature_names.json").write_text(json.dumps(feature_names, indent=1))
    print(f"\nfeatures: {len(numeric)} numeric + {len(cat_names)} one-hot = {len(feature_names)}")
    print("artifacts -> data/processed/, models/encoder.pkl, models/feature_names.json")


if __name__ == "__main__":
    main()
