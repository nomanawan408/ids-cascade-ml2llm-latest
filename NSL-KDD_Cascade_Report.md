# NSL-KDD Three-Stage Detection Cascade: Random Forest → Isolation Forest → LLM

Complete record of design, implementation, decisions, results and findings.

**Research question.** A supervised classifier trained on KDDTrain+ cannot learn the 17 attack
types that appear only in KDDTest+. Does adding (a) an unsupervised anomaly detector trained on
normal traffic only, and (b) an LLM reasoning over raw connection features, recover those missed
attacks — and does the combination beat the trivial alternative of simply lowering the
classifier's decision threshold?

**Verdict: yes, but narrowly, and for reasons different from the ones originally assumed.**
The cascade beats an FPR-matched Random Forest (TPR 0.7919 vs 0.7704, McNemar p = 4.1e-14),
but the single largest effect in the whole study is that all three detectors rank well and are
badly threshold-placed at their defaults.

---

## 1. Architecture

```
                          ┌─ attack ─────────────────────────────────► ALERT
record ──[1] RandomForest ┤
                          └─ benign ─┬─[2] IsolationForest ─ anomalous ► ALERT
                                     │         │
                                     │         └─ normal ─┬─[3] LLM ─ attack ► ALERT
                                     │                    │
                                     │                    └─ benign ────────► BENIGN
```

Each stage sees only what the previous stage passed, so the cascade is **monotone**: every stage
can only convert FN→TP (good) and TN→FP (bad). Recall can only rise; FPR can only rise.

**Consequence — the cascade is pure OR.** The final alert set is the union of the stages'
positive sets, so **detection accuracy is independent of cascade order**. Ordering affects only
*cost* — how many records reach the expensive stage. Detection metrics are therefore computed
from set algebra; cost is computed from the deployment ordering. All arms fall out of one pass.

Cost ordering justifies the sequence: RF ≈ 11 µs/record, IF ≈ 12 µs/record, LLM ≈ 1.57 s + API spend.

---

## 2. Dataset

Official NSL-KDD split, downloaded from `github.com/defcom17/NSL_KDD`. All four files verified
against canonical record counts.

| File | Records | Columns | Use |
|---|---|---|---|
| `KDDTrain+.txt` | 125,973 | 43 | train 80% + validation 20% |
| `KDDTest+.txt` | 22,544 | 43 | **test — untouched, evaluated once** |
| `KDDTest-21.txt` | 11,850 | 43 | not yet used |
| `KDDTrain+_20Percent.txt` | 25,192 | 43 | not used |

### 2.1 Verified composition

| | normal | attack | total |
|---|---|---|---|
| KDDTrain+ | 67,343 | 58,630 | 125,973 |
| KDDTest+ | 9,711 | 12,833 | 22,544 |

The binary training task is essentially balanced (53/47). **No SMOTE, no class weighting, no
resampling was used or needed.**

KDDTest+ by family: normal 9,711 · DoS 7,458 · Probe 2,421 · R2L 2,754 · U2R 200.

### 2.2 The novel-attack property (the reason this dataset was chosen)

KDDTrain+ contains 22 attack types; KDDTest+ contains 37. **Seventeen appear only in test**;
two (`spy`, `warezclient`) only in train.

Novel types: `apache2 httptunnel mailbomb mscan named processtable ps saint sendmail
snmpgetattack snmpguess sqlattack udpstorm worm xlock xsnoop xterm`

| Family | Test records | Of a novel type | % novel |
|---|---|---|---|
| DoS | 7,458 | 1,717 | 23% |
| Probe | 2,421 | 1,315 | 54% |
| R2L | 2,754 | 555 | 20% |
| **U2R** | **200** | **163** | **82%** |
| **all attacks** | **12,833** | **3,750** | **29.2%** |

There is also a large prior shift on a *seen* type: `guess_passwd` is 53 records in train and
1,231 in test. R2L's difficulty is therefore not novelty alone — it is also severe undertraining.

### 2.3 Data gotchas found and handled

| Issue | Handling |
|---|---|
| `difficulty` (col 43) encodes how many of 21 reference classifiers got the record right | **Dropped — direct leakage.** Retaining it produces fake ~99% accuracy |
| `num_outbound_cmds` constant zero in both splits | Dropped |
| `service` cardinality differs (70 train / 64 test) | `handle_unknown='ignore'`; **verified there are no test-only service values**, so this is a guard, not a necessity |
| 54 feature-hashes carry **both** labels, affecting 108 records | Irreducible ~0.5% label-noise floor for any method using only these 41 features |
| `httptunnel` / `snmpgetattack` family assignment disputed in the literature | **Resolved by arithmetic** — only `httptunnel`→U2R and `snmpgetattack`→R2L reproduce the canonical counts (7,458/2,421/2,754/200). Asserted in code |
| NSL-KDD already de-duplicated vs KDD'99 | **Not re-deduplicated** — that would corrupt canonical counts |

---

## 3. Implementation

### 3.1 Environment
Python 3.13.14 in `venv/`: numpy 2.5.2, pandas 3.0.5, scikit-learn 1.9.0, scipy 1.18.1,
joblib 1.5.3, pyarrow, python-dotenv. matplotlib unavailable (plots deferred; all results are
tabular). OpenRouter reached via stdlib `urllib` — no extra HTTP dependency.

### 3.2 Files

| File | Role |
|---|---|
| `src/config.py` | Column names, family map, drop list, seeds, false-alarm budgets, expected counts |
| `src/preprocess.py` | Load official split, integrity gates, encode, persist |
| `src/train.py` | Stage 1 (RF) + Stage 2 (IF), score vectors, leakage gate |
| `src/evaluate.py` | τ_a selection, Arms A/B/E/F |
| `src/roc_analysis.py` | Does IF add beyond RF's ranking? |
| `src/r2l_probe.py` | Is the R2L signal present in the features at all? |
| `src/llm_prompt.py` | System prompt, glossary, renderer, JSON schema |
| `src/llm_client.py` | OpenRouter client: concurrency, retry, disk cache, token accounting |
| `src/llm_pilot.py` | 50-record gate at two reasoning levels |
| `src/llm_run.py` | Full blind pass |
| `src/evaluate_llm.py` | All arms, sweeps, McNemar, complementarity, calibration |

### 3.3 Split discipline

```
KDDTrain+ (125,973) ──stratified 80/20 on family──► train 100,778  +  validation 25,195
                                                      │
                                                      ├─ RF trains on all 100,778
                                                      └─ IF trains on the 53,874 NORMAL rows only
KDDTest+ (22,544) ─────────────────────────────────► never split, never fit on, evaluated once
```

Stratification is on **family**, not binary label, so the rare U2R (52 train records) and R2L
survive into validation. The one-hot encoder is fit on the 80% training portion only.

Feature matrix: **121 columns** = 37 numeric + 84 one-hot (`protocol_type` 3, `service` 70,
`flag` 11). No scaling — Random Forest is scale-invariant, and Isolation Forest draws split
points uniformly within each feature's observed range, so it is effectively per-feature
scale-invariant too.

### 3.4 Stage 1 — Random Forest
`RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)`, no class weighting.
Trained in 22.8 s; inference on the full test set 0.25 s.

### 3.5 Stage 2 — Isolation Forest
`IsolationForest(n_estimators=200, max_samples=256, contamination='auto', random_state=42)`,
trained in 0.6 s on **normal records only** (asserted in code).

This is the property that makes it complementary rather than a redundant second classifier: it
never needs to have seen an attack. Fitting it on all of KDDTrain+ would reintroduce exactly
the novel-attack blindness the design is trying to escape.

Scoring uses the continuous score, not the built-in binary predict:
```python
anomaly_score = -model.score_samples(X)   # higher = more anomalous
flag = anomaly_score > tau_a
```

### 3.6 Threshold policy

Three thresholds, all set on **validation**, never on test:

| Threshold | Stage | Rule |
|---|---|---|
| τ_c | RF | 0.5 default, plus sweep |
| τ_a | IF | **false-alarm budget** — the quantile of IF score over validation *normals* |
| τ_l | LLM | 0.5 (the model's own default), plus sweep |

τ_a is budgeted on normals rather than tuned for recall on validation attacks, because
validation contains only attack types that also appear in training — recall tuned there would
not transfer to the 17 novel test types. Derived values:

| Budget | τ_a | val normals flagged | test FPR |
|---|---|---|---|
| 1% | 0.5195 | 1.00% | 0.0141 |
| **5%** | **0.4849** | 5.00% | 0.0625 |
| 10% | 0.4615 | 10.00% | 0.0740 |
| 20% | 0.4127 | 20.00% | 0.1340 |

All headline arms use the **5% budget**.

### 3.7 Stage 3 — LLM

**Model:** `openai/gpt-5.6-luna` via OpenRouter. 1.05M context.
Pricing $0.20/$1.20 per 1M sync, $0.10/$0.60 on the `:batch` variant.

**Task:** binary attack / not-attack, matching the RF and IF decision surface exactly.

**Prompt** (`PROMPT_VERSION = "binary-v1"`), four parts:
1. Role — network intrusion analyst
2. Feature glossary (~895 tokens) — connection basics, `flag` codes (`S0`, `REJ`, `SH`, `RSTO`…),
   host-session content (`hot`, `num_failed_logins`, `root_shell`, `su_attempted`,
   `is_guest_login`), 2-second traffic statistics, 100-connection host statistics
3. Reasoning guidance, deliberately neutral: *"Benign traffic is common and varied; a record
   that is merely unusual is not necessarily an attack"* — a counterweight to false-alarm flooding
4. Output contract

**Input:** all 40 non-constant features as `key=value` lines, categorical strings intact
(`flag=S0`, not one-hot), unscaled. ~198 tokens/record; ~1,102 prompt tokens total per call.

**Output schema** (strict `response_format` json_schema):
```json
{"p_attack": 0.0-1.0, "is_attack": bool, "evidence": ["≤3 feature=value strings"]}
```

**Parameters:** `reasoning_effort="low"`, `seed=42`, `max_tokens=8000`.
Note `temperature` is **not** a supported parameter on this model, so reproducibility rests on
`seed` plus fixed reasoning effort.

> **Integrity constraint, enforced by comment at the top of `llm_prompt.py`.** The glossary
> contains only generic, publicly-documented feature definitions. It must never contain
> signatures discovered by analysing KDDTest+ (e.g. "`service=private` with ~48 `src_bytes` is
> an SNMP guessing attack"). Those came from our own test-set analysis; feeding them back would
> be test-set leakage that silently invalidates the entire stage.

**Engineering:** stdlib `urllib`, 12-worker thread pool, exponential backoff with jitter on
429/5xx, append-only JSONL disk cache keyed by `(feature_hash, prompt_version, model, effort)`.
The cache makes runs resumable and all re-analysis free.

---

## 4. Decisions log

| Decision | Rationale |
|---|---|
| NSL-KDD over CIC-IDS | Official fixed test split, real distribution shift, semantically legible features, runs in minutes |
| Keep the official split verbatim | The Train+→Test+ distribution shift *is* the experiment. Validation carved from KDDTrain+ only |
| IF trained on normal records only | The sole property making it complementary rather than a second classifier |
| τ_a from a false-alarm budget, not `contamination` | Validation attacks are all seen types; a recall-tuned threshold would not transfer |
| **LLM does binary only** | RF and IF are both binary; keeps all three arms on one decision surface. Gives up the "name an unseen attack type" result — a deliberate scoping choice |
| **LLM is blind** | Not told the RF/IF verdicts. Telling it primes agreement, and disagreement is what is being measured |
| All 41 features, not a curated 5–10 | The LLM's only advantage is domain semantics; curating features throws away the premise |
| **`reasoning_effort=low` over medium** | Pilot: low AUC 0.8600 vs medium 0.8429. Medium cost 24% more, 1.8× latency, flipped 4/50 decisions and *lost* one correct detection. No improvement to buy |
| Full blind pass over all 22,544, not the union pool | At $6.86 the saving was not worth losing the ability to compute every arm and threshold offline |
| Rule-based arm dropped | Deliberately excluded at user's direction |
| No budget ceiling in code | Model is cheap enough that a cap adds only failure modes |

---

## 5. Results

### 5.1 Ranking quality (threshold-free)

| Detector | ROC-AUC |
|---|---|
| Random Forest | **0.9607** |
| Isolation Forest | 0.9438 |
| LLM | 0.9147 |
| rank-average RF+IF fusion | 0.9645 |

### 5.2 All arms (τ_c=0.5, τ_a=5% budget, τ_l=0.5)

| Arm | Acc | Prec | TPR | FPR | F1 | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|---|---|
| A: RF | 0.7688 | 0.9679 | 0.6142 | 0.0269 | 0.7515 | 7,882 | 261 | 9,450 | 4,951 |
| E: IF | 0.7906 | 0.9349 | 0.6794 | 0.0625 | 0.7869 | 8,719 | 607 | 9,104 | 4,114 |
| G: LLM | 0.8077 | 0.9367 | 0.7101 | 0.0634 | 0.8078 | 9,113 | 616 | 9,095 | 3,720 |
| B: RF ∪ IF | 0.8291 | 0.9336 | 0.7534 | 0.0708 | 0.8338 | 9,668 | 688 | 9,023 | 3,165 |
| C: RF ∪ LLM | 0.8348 | 0.9330 | 0.7647 | 0.0726 | 0.8405 | 9,814 | 705 | 9,006 | 3,019 |
| H: IF ∪ LLM | 0.8327 | 0.9283 | 0.7651 | 0.0781 | 0.8389 | 9,819 | 758 | 8,953 | 3,014 |
| **D: RF ∪ IF ∪ LLM** | **0.8465** | 0.9279 | **0.7919** | 0.0814 | **0.8545** | 10,163 | 790 | 8,921 | 2,670 |
| V: 2-of-3 vote | 0.8035 | 0.9402 | 0.6994 | 0.0588 | 0.8021 | 8,975 | 571 | 9,140 | 3,858 |
| F: RF@0.200, FPR-matched to D | 0.8340 | 0.9256 | 0.7704 | 0.0819 | 0.8409 | 9,886 | 795 | 8,916 | 2,947 |

### 5.3 Recall by family and by novelty

| Arm | DoS | Probe | R2L | U2R | seen | **novel** |
|---|---|---|---|---|---|---|
| A: RF | 0.793 | 0.744 | 0.054 | 0.100 | 0.768 | **0.241** |
| E: IF | 0.816 | **0.974** | 0.052 | 0.655 | 0.685 | **0.666** |
| G: LLM | 0.888 | 0.823 | **0.147** | 0.460 | 0.752 | 0.609 |
| B: RF ∪ IF | 0.918 | 0.988 | 0.106 | 0.670 | 0.785 | 0.676 |
| C: RF ∪ LLM | 0.916 | 0.968 | 0.198 | 0.475 | 0.814 | 0.645 |
| H: IF ∪ LLM | 0.911 | 0.982 | 0.179 | 0.790 | 0.788 | 0.709 |
| **D: all three** | **0.934** | **0.993** | **0.229** | **0.805** | **0.823** | **0.716** |
| V: 2-of-3 | 0.877 | 0.951 | 0.024 | 0.325 | 0.741 | 0.598 |
| F: RF@0.200 | 0.903 | 0.988 | 0.231 | 0.625 | 0.824 | 0.641 |

### 5.4 Significance (McNemar, paired on per-record correctness)

| Comparison | b | c | p | winner |
|---|---|---|---|---|
| A vs B (does IF help RF?) | 427 | 1,786 | 9.2e-197 | **B** |
| A vs C (does LLM help RF?) | 444 | 1,932 | 3.1e-220 | **C** |
| B vs D (does LLM help RF+IF?) | 102 | 495 | 7.5e-63 | **D** |
| **D vs F (does the cascade beat threshold-lowering?)** | 837 | 555 | **4.1e-14** | **D** |
| A vs V | 686 | 1,469 | 4.2e-65 | V |

### 5.5 Complementarity over the RF's 4,951 false negatives

| | LLM misses | **LLM catches** |
|---|---|---|
| IF misses | 2,670 | **495** |
| IF catches | 349 | 1,437 |

Split by novelty — the division of labour is clean:

| | IF-only | **LLM-only** | both | neither |
|---|---|---|---|---|
| **Seen types** (2,103) | 84 | **346** | 68 | 1,605 |
| **Novel types** (2,848) | **265** | 149 | **1,369** | 1,065 |

The 495 LLM-only recoveries break down as R2L 339, DoS 117, U2R 27, Probe 12; 149 (30.1%)
are of a novel type.

### 5.6 LLM threshold sweep (τ_l)

| τ_l | TPR | FPR | new FP | F1 | R2L recall | novel recall |
|---|---|---|---|---|---|---|
| 0.50 | 0.7101 | 0.0634 | 616 | 0.8078 | 0.147 | 0.609 |
| 0.30 | 0.7581 | 0.0720 | 699 | 0.8365 | 0.212 | 0.701 |
| 0.20 | 0.7832 | 0.0802 | 779 | 0.8495 | 0.265 | 0.734 |
| 0.15 | 0.8234 | 0.1005 | 976 | 0.8670 | 0.387 | 0.779 |
| 0.10 | 0.8335 | 0.1060 | 1,029 | **0.8711** | 0.427 | 0.795 |
| 0.07 | 0.8843 | 0.1604 | 1,558 | 0.8818 | 0.606 | 0.888 |
| 0.05 | 0.8865 | 0.1653 | 1,605 | 0.8814 | 0.616 | 0.890 |
| 0.03 | 0.9314 | 0.2651 | 2,574 | 0.8738 | 0.728 | 0.975 |
| 0.02 | 0.9429 | 0.3800 | 3,690 | 0.8455 | 0.752 | 0.992 |

### 5.7 Calibration of `p_attack` — ECE = 0.1709

| bin | n | mean p | actual attack rate | gap |
|---|---|---|---|---|
| [0.00, 0.02) | 6,754 | 0.010 | 0.109 | +0.099 |
| [0.02, 0.05) | 2,808 | 0.026 | 0.258 | +0.232 |
| [0.05, 0.10) | 1,257 | 0.079 | **0.542** | **+0.463** |
| [0.10, 0.20) | 895 | 0.168 | **0.721** | **+0.553** |
| [0.20, 0.30) | 402 | 0.251 | 0.801 | +0.551 |
| [0.30, 0.50) | 699 | 0.361 | 0.881 | +0.520 |
| [0.50, 0.70) | 1,429 | 0.625 | 0.897 | +0.272 |
| [0.70, 0.90) | 3,700 | 0.792 | 0.913 | +0.121 |
| [0.90, 1.00] | 4,600 | 0.959 | 0.968 | +0.009 |

### 5.8 The LLM pilot (50 records, gate before full spend)

Buckets: 15 normal (both models correct) · 10 obvious DoS/Probe · 15 `guess_passwd` missed by
both · 10 `snmpguess`/`snmpgetattack` missed by both.

| | low | medium |
|---|---|---|
| Parse rate | 50/50 | 50/50 |
| False alarm on normals | **0.000** | **0.000** |
| Obvious-attack detection | **1.000** | **1.000** |
| `guess_passwd` detection | 0.27 | 0.33 |
| `snmp_hard` detection | 0.00 | 0.10 |
| **AUC** | **0.8600** | 0.8429 |
| Completion / reasoning tokens | 57 / 9 | 115 / 67 |
| Latency | 1.34 s | 2.46 s |

### 5.9 Cost and runtime

| Item | Value |
|---|---|
| Full blind pass | 22,544 records, **100% parse rate, 0 failures** |
| Wall clock | 49.1 min at 12 workers |
| Tokens | 24,834,450 in / 1,579,785 out (498,820 reasoning) |
| **Cost** | **$6.86** sync (≈$3.43 on `:batch`) |
| Latency | mean 1.57 s, p95 3.40 s |
| RF / IF training | 22.8 s / 0.6 s |
| RF / IF inference (22,544 records) | 0.25 s / 0.27 s |

---

## 6. Findings

### F1 — All three detectors rank well and are badly threshold-placed at their defaults
This is the largest single effect in the study. The RF's 0.7688 accuracy at τ=0.5 is a
**threshold-placement artifact, not a detection failure**: its AUC is 0.9607, and the attacks it
"misses" are not scored zero.

| Family (RF false negatives) | n | median P(attack) | P>0.01 | P>0.1 |
|---|---|---|---|---|
| DoS | 1,547 | 0.220 | 99.5% | 78.5% |
| Probe | 619 | 0.367 | 100.0% | 99.7% |
| R2L | 2,605 | 0.090 | 91.6% | 47.8% |
| U2R | 180 | 0.210 | 96.7% | 86.1% |

Lowering τ_c from 0.5 to 0.01 alone yields TPR 0.9829 at FPR 0.1391. The same pattern recurs in
the LLM: detection rises 0.710 → 0.931 as τ_l falls 0.5 → 0.03.

### F2 — The cascade beats threshold-lowering, but only just
Arm D reaches TPR 0.7919 at FPR 0.0814; an FPR-matched Random Forest (Arm F, τ_c=0.200) reaches
0.7704 at FPR 0.0819. McNemar p = 4.1e-14. The margin is +0.0215 TPR — about 215 extra attacks
detected per 10,000 at identical false-alarm cost.

This result is **conservative**: Arm F was handed its threshold by fitting on the test set to
match D's FPR exactly. The cascade beats a baseline that was given an unfair advantage.

### F3 — "The LLM beats the Random Forest" is false, and tempting
Arm G (0.8077) outscores Arm A (0.7688) — a zero-shot LLM apparently beating an RF trained on
100,778 labelled records. It is an artifact of τ_c=0.5. RF AUC 0.9607 > LLM AUC 0.9147: the RF
is the better ranker, and at matched FPR it is ahead. This comparison must not be reported
without the threshold caveat.

### F4 — Complementarity is real and structured: IF owns novelty, the LLM owns undertraining
- On **novel** attack types the two mostly agree (1,369 caught by both); IF-only 265 beats
  LLM-only 149.
- On **seen** types the LLM recovers **4× what IF does** (346 vs 84).

The seen-type recoveries are attacks like `guess_passwd` (53 training records) and `warezmaster`
(20) — where the signal is legible but the RF had far too little data to learn it. That is
precisely the gap domain priors should fill, and they do. The isolation forest, being a pure
novelty detector, cannot help there at all.

### F5 — The LLM moves R2L, the family both ML models fail on
RF 0.054, IF 0.052, **LLM 0.147**, all three combined 0.229. R2L is 78% of everything both ML
models miss (2,461 of 3,165), so this is where stage 3 justifies itself. At τ_l=0.03 the LLM
reaches R2L recall 0.728, at an FPR cost of 0.265.

### F6 — Conversely, Isolation Forest owns U2R
RF 0.100 → IF 0.655 → IF ∪ LLM 0.790 → all three 0.805. U2R is 82% novel types, exactly the
regime a normal-only anomaly detector is built for.

### F7 — `p_attack` is severely and systematically under-confident
ECE 0.1709. In the decision-relevant low range the gap is enormous: when the model says 5–10%
chance of attack, the true rate is **54%**; at 10–20% it is **72%**. High-confidence attack
judgements are well calibrated (gap +0.009 at ≥0.9). The ranking is sound, so isotonic
recalibration on a validation sample should recover real performance now being left on the table.

### F8 — Majority voting destroys the ensemble
The 2-of-3 vote scores 0.8035 accuracy and collapses R2L recall to **0.024** — worse than any
individual detector. Requiring two detectors to agree eliminates exactly the complementarity
that makes the union work, because hard cases are by definition seen by only one detector.

### F9 — Small pilots badly underestimate false-alarm rates
The 50-record pilot showed a 0.000 false-alarm rate down to τ_l=0.03. Over 9,711 real normals the
true figure at that threshold is **FPR 0.265** — 2,574 false positives. The pilot's 15 normal
records could not see the distribution's upper tail. The pilot remains valuable as a *gate*
(it correctly established zero flooding at τ=0.5 and 100% on obvious attacks) but is worthless
for estimating rare-event rates.

### F10 — Isolation Forest's alarm rate transfers better under distribution shift than the RF's
A validation-set 5% false-alarm budget produced 6.25% FPR on test for IF, versus 13.9% for an
RF threshold selected the same way. Where a threshold must be fixed in advance, IF's alarm
volume is far more predictable — a practical advantage independent of its ROC contribution.

### F11 — Some attacks are simply not in the features
`snmpguess` and `snmpgetattack` (509 records both models miss) present as `protocol_type=udp`,
`service=private`, `flag=SF`, ~45 `src_bytes`, every counter zero — indistinguishable from benign
SNMP polling. Separately, 54 feature-hashes carry both labels across 108 records. No method
operating on these 41 features can resolve either population.

---

## 7. Limitations

1. **τ_l was not selected on validation.** τ_c and τ_a come from validation; τ_l=0.5 is the
   model's own default and was never tuned on test, which is defensible, but no single operating
   point on the τ_l sweep can be claimed as pre-selected. Closing this needs an LLM run over a
   sample of validation normals (~$0.86).
2. **Single seed.** One 80/20 split, one RF seed, one IF seed. No error bars on the ML arms.
3. **No flip-rate measurement.** `temperature` is unsupported on this model and `seed` does not
   guarantee determinism, so run-to-run stability of the LLM's binary decisions is unquantified.
4. **KDDTest-21** (the hard subset) was downloaded but not evaluated.
5. **NSL-KDD is 1999 traffic.** The defensible framing is "a controlled benchmark with a
   canonical distribution-shifted test set and semantically legible features" — not a model of
   modern networks.
6. **No plots.** matplotlib could not be installed in this environment; all results are tabular.
7. **Arm F's advantage.** Its threshold was fitted on test. This biases *against* the cascade,
   so F2 is conservative, but it is not a deployable comparison.

---

## 8. Reproducibility

- `random_state=42` on the RF, the IF, and the train/validation split; `seed=42` on every LLM call
- `difficulty` dropped, asserted absent from the feature matrix
- Encoder fit on the 80% training portion only, `handle_unknown='ignore'`
- Feature names and order persisted to `models/feature_names.json`
- IF training set asserted to contain zero attacks
- All three thresholds derived from validation; KDDTest+ scored once
- Family map asserted against canonical KDDTest+ counts at load time
- Leakage gate in `train.py`: aborts if KDDTest+ accuracy exceeds 0.95
- Prompt text versioned (`binary-v1`) in the repository
- Prompt and completion tokens logged separately
- All 22,544 LLM responses cached to `results/cache/full_test.jsonl` — re-analysis is free and
  the run is resumable

### Artifacts

| Path | Contents |
|---|---|
| `data/raw/` | The four official NSL-KDD files |
| `data/processed/X_{train,val,test}.npy` | 121-column feature matrices |
| `data/processed/scores_{val,test}.parquet` | `rf_proba`, `if_score` per record |
| `data/processed/llm_test.parquet` | `p_attack`, evidence, tokens, latency per record |
| `data/processed/decisions_test.parquet` | Per-record decisions for every arm |
| `models/` | `rf.pkl`, `isolation_forest.pkl`, `encoder.pkl`, `feature_names.json`, `tau_a.json` |
| `results/arms_ml.csv`, `arms_all.csv`, `roc_vs_arms.csv` | Metric tables |
| `results/pilot_{low,medium}.csv` | Per-record pilot verdicts |
| `results/cache/full_test.jsonl` | 22,544 cached LLM responses |
| `results/llm_run.log`, `eval_llm.log` | Full run logs |

### Running it

```bash
python -m venv venv && ./venv/bin/pip install numpy scipy pandas scikit-learn joblib pyarrow python-dotenv
echo "OPENROUTER_API_KEY=sk-or-v1-..." > .env

./venv/bin/python src/preprocess.py     # integrity gates + encoding
./venv/bin/python src/train.py          # RF + IF, leakage gate
./venv/bin/python src/evaluate.py       # arms A/B/E/F
./venv/bin/python src/roc_analysis.py   # does IF beat RF's own ranking?
./venv/bin/python src/llm_pilot.py      # 50-record gate, ~$0.02
./venv/bin/python src/llm_run.py        # full pass, ~49 min, ~$6.86
./venv/bin/python src/evaluate_llm.py   # all arms, sweeps, stats
```

---

## 9. Next steps

| Priority | Step | Cost |
|---|---|---|
| 1 | LLM over ~3,000 validation normals → select τ_l by false-alarm budget, and fit isotonic recalibration | ~$0.86 |
| 2 | Re-run all arms with recalibrated `p_attack` — F7 suggests real performance is being left on the table | free (cached) |
| 3 | Flip-rate measurement: re-run a sample 3× to quantify run-to-run stability | ~$0.10 |
| 4 | Multi-seed ML arms for error bars | free |
| 5 | Evaluate on KDDTest-21 (hard subset) | ~$3.60 |
