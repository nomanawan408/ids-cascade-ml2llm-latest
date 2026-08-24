"""Full blind pass: LLM verdict on every KDDTest+ record.

Blind = the model is never told what the RF or the Isolation Forest decided.
Every response is disk-cached by feature-hash, so this is resumable and re-analysis is free.
Output: data/processed/llm_test.parquet with p_attack per record, from which every arm,
threshold sweep and vote rule is computed offline with no further API calls.
"""
import hashlib
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C
import llm_prompt as P
import llm_client as LC

MODEL = "openai/gpt-5.6-luna"
EFFORT = "low"
WORKERS = 12


def fhash(row):
    return hashlib.md5("|".join(str(row[f]) for f in P.LLM_FEATURES).encode()).hexdigest()[:16]


def main():
    raw = pd.read_csv(C.RAW / "KDDTest+.txt", header=None, names=C.COLUMNS)
    sc = pd.read_parquet(C.PROC / "scores_test.parquet")
    assert len(raw) == len(sc) == 22544

    print(f"building {len(raw):,} prompts ...", flush=True)
    items = [(i, fhash(r), P.build_messages(r)) for i, r in raw.iterrows()]

    t0 = time.time()
    res = LC.run_batch(items, MODEL, EFFORT, P.RESPONSE_SCHEMA,
                       cache_name="full_test", workers=WORKERS,
                       prompt_version=P.PROMPT_VERSION, progress_every=500)
    elapsed = time.time() - t0

    rows = []
    for i in range(len(raw)):
        parsed, meta = res.get(i, (None, {}))
        rows.append({
            "p_attack": (parsed or {}).get("p_attack", np.nan),
            "llm_is_attack": (parsed or {}).get("is_attack", None),
            "evidence": "; ".join((parsed or {}).get("evidence", []) or []),
            "llm_ok": parsed is not None,
            "prompt_tokens": meta.get("prompt_tokens", 0),
            "completion_tokens": meta.get("completion_tokens", 0),
            "reasoning_tokens": meta.get("reasoning_tokens", 0),
            "latency": meta.get("latency", 0.0),
            "cached": bool(meta.get("cached", False)),
            "error": meta.get("error", ""),
        })
    out = pd.concat([sc.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out.to_parquet(C.PROC / "llm_test.parquet")

    ok = out[out["llm_ok"]]
    fresh = out[~out["cached"]]
    pt, ct = out["prompt_tokens"].sum(), out["completion_tokens"].sum()
    cost = pt / 1e6 * 0.20 + ct / 1e6 * 1.20

    print("\n" + "=" * 70)
    print(f"parsed        : {len(ok):,}/{len(out):,} ({len(ok)/len(out):.2%})")
    print(f"failures      : {int((~out['llm_ok']).sum()):,}")
    print(f"wall clock    : {elapsed/60:.1f} min   ({len(fresh):,} fresh calls)")
    print(f"tokens        : {pt:,} in / {ct:,} out "
          f"(reasoning {out['reasoning_tokens'].sum():,})")
    print(f"cost (sync)   : ${cost:.2f}")
    print(f"latency/call  : mean {ok['latency'].mean():.2f}s  p95 {ok['latency'].quantile(.95):.2f}s")
    if (~out["llm_ok"]).any():
        print("\nsample errors:")
        print(out.loc[~out["llm_ok"], "error"].value_counts().head(5).to_string())
    print(f"\nsaved -> data/processed/llm_test.parquet")


if __name__ == "__main__":
    main()
