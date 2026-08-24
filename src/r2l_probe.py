"""Is the R2L signal actually PRESENT in the 41 features?

R2L is 78% of everything both models miss. If its records are indistinguishable from normal
traffic in these features, no LLM recovers them and stage 3 is dead on arrival. If the signal
is present but the supervised model simply lacked training examples, the LLM has a real opening.
Costs nothing to answer.
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C

raw = pd.read_csv(C.RAW / "KDDTest+.txt", header=None, names=C.COLUMNS)
sc = pd.read_parquet(C.PROC / "scores_test.parquet")
taus = pd.read_json(C.MODELS / "tau_a.json", typ="series")
raw = pd.concat([raw.reset_index(drop=True), sc[["rf_proba", "if_score", "family", "is_novel"]]], axis=1)
raw["missed_by_both"] = (raw["label"] != "normal") & (raw["rf_proba"] < 0.5) & (raw["if_score"] <= float(taus[0.05]))

normals = raw[raw["label"] == "normal"]
missed = raw[raw["missed_by_both"]]
r2l_missed = missed[missed["family"] == "R2L"]

print("=" * 84)
print("Top R2L types among records BOTH models miss")
print("=" * 84)
print(r2l_missed["label"].value_counts().head(8).to_string())

FEATS = ["duration", "src_bytes", "dst_bytes", "num_failed_logins", "logged_in", "hot",
         "num_compromised", "root_shell", "num_file_creations", "num_access_files",
         "is_guest_login", "count", "srv_count", "same_srv_rate", "dst_host_srv_count"]

print("\n" + "=" * 84)
print("Feature profile: NORMAL vs the R2L records both models miss  (median [p90])")
print("=" * 84)
print(f"{'feature':24s} {'normal':>18s} {'missed R2L':>18s}   separation")
for f in FEATS:
    n, m = normals[f], r2l_missed[f]
    # crude separation: how often the R2L value exceeds the normal 95th percentile
    p95 = n.quantile(0.95)
    sep = (m > p95).mean()
    flag = "  <== STRONG" if sep > 0.5 else ("  <- some" if sep > 0.2 else "")
    print(f"{f:24s} {n.median():8.1f} [{n.quantile(.9):7.1f}] "
          f"{m.median():8.1f} [{m.quantile(.9):7.1f}] {sep:8.1%}{flag}")

print("\n" + "=" * 84)
print("Per-type signatures  (the values an analyst/LLM would actually reason over)")
print("=" * 84)
for t in r2l_missed["label"].value_counts().head(5).index:
    s = r2l_missed[r2l_missed["label"] == t]
    print(f"\n  {t}  (n={len(s)})")
    print(f"    service      : {s['service'].value_counts().head(3).to_dict()}")
    print(f"    flag         : {s['flag'].value_counts().head(3).to_dict()}")
    print(f"    num_failed_logins median={s['num_failed_logins'].median():.0f} "
          f"max={s['num_failed_logins'].max():.0f}  >0 in {(s['num_failed_logins']>0).mean():.0%}")
    print(f"    logged_in={s['logged_in'].mean():.0%}  is_guest_login={s['is_guest_login'].mean():.0%}"
          f"  hot median={s['hot'].median():.0f}")
    print(f"    src_bytes median={s['src_bytes'].median():.0f}  dst_bytes median={s['dst_bytes'].median():.0f}"
          f"  duration median={s['duration'].median():.0f}")

print("\n" + "=" * 84)
print("Does a trivial hand rule separate guess_passwd from normal?")
print("=" * 84)
gp = raw[raw["label"] == "guess_passwd"]
rule = (raw["num_failed_logins"] > 0)
tp = int((rule & (raw["label"] != "normal")).sum()); fp = int((rule & (raw["label"] == "normal")).sum())
print(f"  rule 'num_failed_logins > 0':  fires on {int(rule.sum()):,} records "
       f"-> {tp} attacks, {fp} normals")
print(f"  guess_passwd caught: {int((gp['num_failed_logins']>0).sum())}/{len(gp)} "
      f"({(gp['num_failed_logins']>0).mean():.1%})")
print(f"  normals with num_failed_logins>0: {int((normals['num_failed_logins']>0).sum())} "
      f"of {len(normals):,} ({(normals['num_failed_logins']>0).mean():.2%})")
