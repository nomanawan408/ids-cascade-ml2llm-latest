"""50-record pilot gate, run at reasoning_effort low and medium.

Bucket design - each answers a different question:
  normal_easy   15  both models correct  -> does it OVER-FLAG? (9.4k TNs reach this stage)
  obvious_atk   10  DoS/Probe RF caught  -> floor sanity; missing these means a broken prompt
  guess_passwd  15  missed by BOTH       -> the winnable R2L case (~460 records)
  snmp_hard     10  missed by BOTH       -> the predicted-impossible case (~509 records)
"""
import hashlib
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C
import llm_prompt as P
import llm_client as LC

MODEL = "openai/gpt-5.6-luna"
PRICE = {"batch": (0.10, 0.60), "sync": (0.20, 1.20)}   # $ per 1M (in, out)
N_TEST = 22544


def build_pilot():
    raw = pd.read_csv(C.RAW / "KDDTest+.txt", header=None, names=C.COLUMNS)
    sc = pd.read_parquet(C.PROC / "scores_test.parquet")
    taus = pd.read_json(C.MODELS / "tau_a.json", typ="series")
    d = pd.concat([raw.reset_index(drop=True),
                   sc[["rf_proba", "if_score", "family", "is_novel", "y"]]], axis=1)
    d["rf_pos"] = d["rf_proba"] >= 0.5
    d["if_pos"] = d["if_score"] > float(taus[0.05])
    d["missed_both"] = (d["y"] == 1) & ~d["rf_pos"] & ~d["if_pos"]

    rs = 42
    buckets = {
        "normal_easy": d[(d["y"] == 0) & ~d["rf_pos"] & ~d["if_pos"]].sample(15, random_state=rs),
        "obvious_atk": d[(d["y"] == 1) & d["rf_pos"] & (d["rf_proba"] > 0.95)
                         & d["family"].isin(["DoS", "Probe"])].sample(10, random_state=rs),
        "guess_passwd": d[d["missed_both"] & (d["label"] == "guess_passwd")].sample(15, random_state=rs),
        "snmp_hard": d[d["missed_both"] & d["label"].isin(["snmpguess", "snmpgetattack"])
                       ].sample(10, random_state=rs),
    }
    rows = []
    for name, b in buckets.items():
        b = b.copy(); b["bucket"] = name
        rows.append(b)
    return pd.concat(rows).reset_index(drop=True)


def fhash(row):
    return hashlib.md5("|".join(str(row[f]) for f in P.LLM_FEATURES).encode()).hexdigest()[:16]


def main():
    pilot = build_pilot()
    print(f"pilot set: {len(pilot)} records")
    print(pilot.groupby("bucket")["y"].agg(n="size", attacks="sum").to_string(), "\n")

    items = [(i, fhash(r), P.build_messages(r)) for i, r in pilot.iterrows()]

    results = {}
    for effort in ["low", "medium"]:
        print(f"=== reasoning_effort = {effort} ===")
        res = LC.run_batch(items, MODEL, effort, P.RESPONSE_SCHEMA,
                           cache_name="pilot", workers=8,
                           prompt_version=P.PROMPT_VERSION, progress_every=10)
        rec = []
        for i, r in pilot.iterrows():
            parsed, meta = res.get(i, (None, {}))
            rec.append({
                "bucket": r["bucket"], "label": r["label"], "y": int(r["y"]),
                "rf_proba": r["rf_proba"],
                "p_attack": (parsed or {}).get("p_attack", np.nan),
                "is_attack": (parsed or {}).get("is_attack", None),
                "evidence": "; ".join((parsed or {}).get("evidence", []) or []),
                "ok": parsed is not None,
                "pt": meta.get("prompt_tokens", 0), "ct": meta.get("completion_tokens", 0),
                "rt": meta.get("reasoning_tokens", 0), "lat": meta.get("latency", 0),
                "cached": meta.get("cached", False),
                "err": meta.get("error", ""),
            })
        results[effort] = pd.DataFrame(rec)
        print()

    # ---------------- comparison ----------------
    print("=" * 86)
    print("PILOT RESULTS")
    print("=" * 86)
    summary = []
    for effort, df in results.items():
        ok = df[df["ok"]]
        pred = ok["p_attack"] >= 0.5
        acc = (pred == ok["y"].astype(bool)).mean()
        fa = (ok[ok["y"] == 0]["p_attack"] >= 0.5).mean()
        det = (ok[ok["y"] == 1]["p_attack"] >= 0.5).mean()
        pt, ct, rt = ok["pt"].mean(), ok["ct"].mean(), ok["rt"].mean()
        summary.append(dict(effort=effort, parsed=f"{len(ok)}/{len(df)}", acc=acc,
                            false_alarm=fa, detect=det, prompt_tok=pt, compl_tok=ct,
                            reason_tok=rt, latency=ok["lat"].mean()))
    s = pd.DataFrame(summary)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n" + "-" * 86)
    print("PER-BUCKET detection rate  (p_attack >= 0.5)")
    print("-" * 86)
    piv = {}
    for effort, df in results.items():
        ok = df[df["ok"]]
        piv[effort] = ok.groupby("bucket").apply(
            lambda g: (g["p_attack"] >= 0.5).mean(), include_groups=False)
    pv = pd.DataFrame(piv)
    pv["target"] = ["<= 0.20 (low is good)" if b == "normal_easy" else "high is good"
                    for b in pv.index]
    print(pv.to_string(float_format=lambda v: f"{v:.2f}"))

    print("\n" + "-" * 86)
    print("MEAN p_attack by bucket  (separation matters more than the 0.5 cut)")
    print("-" * 86)
    mp = pd.DataFrame({e: df[df["ok"]].groupby("bucket")["p_attack"].mean()
                       for e, df in results.items()})
    print(mp.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n" + "-" * 86)
    print(f"PROJECTED COST for the full blind pass ({N_TEST:,} records)")
    print("-" * 86)
    print(f"{'effort':>8s} {'in tok':>12s} {'out tok':>11s} {'batch $':>9s} {'sync $':>8s} {'sync hrs @12w':>14s}")
    for r in summary:
        ti, to = r["prompt_tok"] * N_TEST, r["compl_tok"] * N_TEST
        cb = ti / 1e6 * PRICE["batch"][0] + to / 1e6 * PRICE["batch"][1]
        cs = ti / 1e6 * PRICE["sync"][0] + to / 1e6 * PRICE["sync"][1]
        hrs = N_TEST * r["latency"] / 12 / 3600
        print(f"{r['effort']:>8s} {ti:12,.0f} {to:11,.0f} {cb:9.2f} {cs:8.2f} {hrs:14.1f}")

    for effort, df in results.items():
        df.to_csv(C.RESULTS / f"pilot_{effort}.csv", index=False)
    print(f"\nsaved -> results/pilot_low.csv, results/pilot_medium.csv")

    print("\n" + "-" * 86)
    print("SAMPLE VERDICTS (medium)")
    print("-" * 86)
    dm = results["medium"]
    for b in ["normal_easy", "obvious_atk", "guess_passwd", "snmp_hard"]:
        g = dm[(dm["bucket"] == b) & dm["ok"]].head(2)
        for _, r in g.iterrows():
            print(f"  [{b:12s}] truth={r['label']:14s} p_attack={r['p_attack']:.2f}  {r['evidence'][:70]}")


if __name__ == "__main__":
    main()
