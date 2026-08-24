# Intrusion Detection Cascade: Random Forest → Isolation Forest → LLM

A three-stage intrusion-detection cascade evaluated on the **official NSL-KDD split**, testing
whether an unsupervised anomaly detector and an LLM can recover attacks a supervised classifier
structurally cannot learn.

**Research question.** KDDTest+ contains 17 attack types that appear nowhere in KDDTrain+
(3,750 records, 29.2% of all attacks). A supervised classifier cannot learn them. Does adding
(a) an anomaly detector trained only on normal traffic and (b) an LLM reasoning over the raw
connection record recover them — and does the result beat the trivial alternative of simply
lowering the classifier's decision threshold?

## Headline result

| Arm | Attacks caught (TPR) | False alarms (FPR) | Accuracy |
|---|---|---|---|
| Random Forest only | 0.6142 | 0.0269 | 0.7688 |
| Isolation Forest only | 0.6794 | 0.0625 | 0.7906 |
| LLM only | 0.7101 | 0.0634 | 0.8077 |
| **All three combined** | **0.7919** | 0.0814 | **0.8465** |
| Random Forest, threshold retuned to the same FPR | 0.7704 | 0.0819 | 0.8340 |

The cascade beats the retuned-threshold baseline by **+0.0215 TPR at matched false-positive
rate** (McNemar, p = 4.1×10⁻¹⁴). That baseline was *given an unfair advantage* — its threshold
was fitted on the test set — so the margin is a floor.

**The largest effect in the study is not the cascade.** All three detectors rank well and are
badly threshold-placed at their defaults: the Random Forest's AUC is 0.9607 despite 0.7688
accuracy at τ=0.5. See `NSL-KDD_Cascade_Report.md` § Findings F1.

## Setup

```bash
python -m venv venv && ./venv/bin/pip install -r requirements.txt
./venv/bin/python src/fetch_data.py          # NSL-KDD, verified against canonical counts
echo "OPENROUTER_API_KEY=sk-or-v1-..." > .env  # only needed for the LLM stage
```

## Reproducing

```bash
./venv/bin/python src/preprocess.py     # integrity gates, encoding
./venv/bin/python src/train.py          # Random Forest + Isolation Forest  (~24 s)
./venv/bin/python src/evaluate.py       # arms A / B / E / F
./venv/bin/python src/roc_analysis.py   # does the anomaly detector beat threshold tuning?
./venv/bin/python src/r2l_probe.py      # is the R2L signal present in the features at all?
./venv/bin/python src/llm_pilot.py      # 50-record gate, ~$0.02
./venv/bin/python src/llm_run.py        # full pass, 22,544 calls, ~49 min, ~$6.86
./venv/bin/python src/evaluate_llm.py   # all arms, sweeps, McNemar, calibration
```

All 22,544 LLM responses are committed to `results/cache/full_test.jsonl`, so
`evaluate_llm.py` reproduces every published number **without spending anything** — the runner
reads the cache before making a call.

## Dashboards

```bash
./venv/bin/python src/fetch_fonts.py    # once — vendors IBM Plex for offline use
./venv/bin/python src/serve.py          # http://127.0.0.1:8000
```

`/simple` is a presentation summary; `/full` has all nine arms, ROC space, the threshold sweep,
calibration and eleven findings. Fully offline — no CDN, no network.

## Method notes

- **Official split kept verbatim.** KDDTrain+ supplies training and a 20% validation slice;
  KDDTest+ is scored exactly once. No random re-splitting — the distribution shift is the point.
- **The Isolation Forest trains on normal records only.** This is what makes it complementary
  rather than a second classifier; asserted in `train.py`.
- **All three thresholds come from validation**, never the test set. The anomaly threshold is
  set by a false-alarm budget rather than by recall, because validation contains only attack
  types that also appear in training.
- **The LLM is blind** — never told what the other stages decided, since being told primes
  agreement and disagreement is what is being measured.
- **Leakage gate.** Training aborts if test accuracy exceeds 0.95. The `difficulty` column
  encodes how many of 21 reference classifiers got each record right; keeping it fabricates
  ~99% accuracy.

## Layout

```
src/          pipeline: preprocess, train, evaluate, LLM stage, dashboards server
results/      metric tables, logs, dashboards, and the full LLM response cache
models/       small JSON artefacts (thresholds, feature order); .pkl files regenerate in ~23 s
NSL-KDD_Cascade_Report.md   full write-up: method, results, 11 findings, limitations
NSL-KDD_Cascade_Plan.md     the pre-registered design, kept for provenance
```

## Limitations

The LLM threshold τ_l was not selected on validation (the other two were); results use a single
seed with no error bars; run-to-run stability of the LLM is unquantified, since `temperature`
is unsupported on the model used. NSL-KDD is 1999 traffic — the defensible framing is a
controlled benchmark with a canonical distribution-shifted test set, not a model of modern
networks. Full list in the report.

## Dataset

NSL-KDD, downloaded August 2026 from the `defcom17/NSL_KDD` mirror; all four files verified
against canonical record counts (125,973 / 22,544 / 11,850 / 25,192).
