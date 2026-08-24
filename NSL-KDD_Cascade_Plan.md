# NSL-KDD Three-Stage Cascade: RF → Isolation Forest → LLM

**Research question.** A supervised classifier trained on KDDTrain+ cannot detect the 17 attack
types that appear only in KDDTest+. Does adding (a) an unsupervised anomaly detector and
(b) an LLM reasoning over raw connection features recover those missed attacks — and does each
stage earn its cost against the trivial alternative of just lowering the classifier's threshold?

```
                          ┌─ attack ─────────────────────────────────► ALERT
record ──[1] RandomForest ┤
                          └─ benign ─┬─[2] IsolationForest ─ anomalous ► ALERT
                                     │         │
                                     │         └─ normal ─┬─[3] LLM ─ attack ► ALERT
                                     │                    │
                                     │                    └─ benign ────────► BENIGN
```

Each stage sees only what the previous stage passed. The cascade is **monotone**: every stage can
only convert FN→TP (good) and TN→FP (bad). Recall can only rise; FPR can only rise. This shapes
every metric choice below.

Cost ordering justifies the sequence: RF ≈ microseconds, IF ≈ microseconds, LLM ≈ ~1s + API spend.
The expensive stage sees the fewest records.

---

## Phase 0 — Data

| File | Records | Use |
|---|---|---|
| `KDDTrain+.txt` | 125,973 | train (80%) + validation (20%, stratified) |
| `KDDTest+.txt` | 22,544 | **the only test set — touched once** |
| `KDDTest-21.txt` | 11,850 | secondary "hard subset" result |

Files are headerless CSV with **43 columns**: 41 features + `label` + `difficulty`.

**KDDTest+ composition:** normal 9,711 · DoS 7,458 · Probe 2,421 · R2L 2,754 · U2R 200.

**Novel attack types — verified against the downloaded files.** KDDTrain+ contains 22 attack types;
KDDTest+ contains 37. Seventeen appear only in test, and two (`spy`, `warezclient`) only in train.

| Family | Test records | Of which a novel type | % novel |
|---|---|---|---|
| DoS | 7,458 | 1,717 | 23% |
| Probe | 2,421 | 1,315 | 54% |
| R2L | 2,754 | 555 | 20% |
| **U2R** | **200** | **163** | **82%** |
| **total attacks** | **12,833** | **3,750** | **29.2%** |

The novel types: `apache2 httptunnel mailbomb mscan named processtable ps saint sendmail
snmpgetattack snmpguess sqlattack udpstorm worm xlock xsnoop xterm`.

Note also a large prior shift on a *seen* type: `guess_passwd` is 53 records in train and 1,231 in
test. R2L's difficulty is therefore not novelty alone.

**KDDTrain+ binary balance:** 67,343 normal / 58,630 attack — essentially 53/47.
**No SMOTE, no class weighting, no resampling.** The binary task is already balanced.

### Critical properties
- **17 attack types appear in KDDTest+ but never in KDDTrain+.** This is the entire point of the
  dataset and the reason the cascade might work.
- **Expect ~77–82% binary accuracy on KDDTest+**, not 99%. Anything near 99% means a bug —
  almost certainly the `difficulty` column leaking in, or an accidental random re-split.
- **Do not de-duplicate.** Removing duplicates is what NSL-KDD already did over KDD'99; re-running
  dedup corrupts the canonical record counts and breaks comparability with published results.
- **Do not create your own train/test split.** Train+ → Test+ as-is. The distribution shift *is*
  the experiment.

---

## Phase 1 — Preprocessing

### 1.1 Columns
```
duration, protocol_type, service, flag, src_bytes, dst_bytes, land, wrong_fragment, urgent,
hot, num_failed_logins, logged_in, num_compromised, root_shell, su_attempted, num_root,
num_file_creations, num_shells, num_access_files, num_outbound_cmds, is_host_login,
is_guest_login, count, srv_count, serror_rate, srv_serror_rate, rerror_rate, srv_rerror_rate,
same_srv_rate, diff_srv_rate, srv_diff_host_rate, dst_host_count, dst_host_srv_count,
dst_host_same_srv_rate, dst_host_diff_srv_rate, dst_host_same_src_port_rate,
dst_host_srv_diff_host_rate, dst_host_serror_rate, dst_host_srv_serror_rate,
dst_host_rerror_rate, dst_host_srv_rerror_rate, label, difficulty
```

### 1.2 Mandatory drops
| Column | Why |
|---|---|
| `difficulty` | **Leakage.** It encodes how many of 21 reference classifiers got the record right. Including it produces fake ~99% scores. |
| `num_outbound_cmds` | Constant zero in both train and test. |

### 1.3 Categorical encoding
`protocol_type` (3 values) · `flag` (11) · `service` (~70).

Verified against the files: KDDTrain+ has 70 services, KDDTest+ has 64, and **no test service is
absent from train**. Still fit `OneHotEncoder(handle_unknown='ignore')` on **train only** — as a
guard for KDDTest-21 and for correctness, not because this file pair needs it. Fitting the encoder
on train+test would be leakage.

One shared encoded matrix serves both models. **No scaling is required**: Random Forest is
scale-invariant, and Isolation Forest draws split points uniformly within each feature's observed
range, so it is effectively per-feature scale-invariant too. (Persist a `StandardScaler` anyway if
a One-Class SVM or autoencoder is added later.)

### 1.4 Labels
```
binary:  label == 'normal'  ->  0 (benign),  else 1 (attack)
family:  DoS | Probe | R2L | U2R | normal
```

Family map (attack type → family; ✱ = test-only, absent from KDDTrain+):

- **DoS** — back, land, neptune, pod, smurf, teardrop, ✱apache2, ✱udpstorm, ✱processtable, ✱mailbomb
- **Probe** — satan, ipsweep, nmap, portsweep, ✱mscan, ✱saint
- **R2L** — guess_passwd, ftp_write, imap, phf, multihop, warezmaster, warezclient, spy,
  ✱sendmail, ✱named, ✱snmpgetattack, ✱snmpguess, ✱xlock, ✱xsnoop, ✱worm
- **U2R** — buffer_overflow, loadmodule, rootkit, perl, ✱httptunnel, ✱ps, ✱sqlattack, ✱xterm

`snmpgetattack` and `httptunnel` are assigned inconsistently across the literature, but for this
dataset the choice is **determined, not preferential**: only `httptunnel`→U2R and
`snmpgetattack`→R2L reproduce the canonical KDDTest+ family counts (7,458 / 2,421 / 2,754 / 200).
Verified by summing the per-type counts. Use that assignment.

Persist a per-record `is_novel_type` flag (attack type not present in KDDTrain+) — every headline
analysis is split on it.

### 1.5 Artifacts to persist
`encoder.pkl`, the exact `feature_names` list and order, `family_map.json`, and the processed
matrices as parquet. Without the saved feature order, inference silently misaligns columns.

---

## Phase 2 — Splits and threshold discipline

```
KDDTrain+ ──stratified 80/20──► train (100,778)  +  validation (25,195)
                                   │
                                   ├─ RF trains on all of train
                                   └─ IF trains on the NORMAL rows of train only (~53,900)
```

Three thresholds, **all set on validation, never on Test+**:

| Threshold | Stage | How it is set |
|---|---|---|
| τ_c | RF | default 0.5, plus a sweep |
| τ_a | IF | **false-alarm budget**: τ such that IF flags X% of *validation normals*. Sweep X ∈ {1, 5, 10, 20}% |
| τ_l | LLM | sweep `p_attack` from 0→1 |

The false-alarm-budget framing for τ_a is deliberate. Picking τ_a by recall on validation *attacks*
would tune it on seen attack types only, which is exactly what will not transfer to the novel types
in Test+. Setting an alert budget instead is both more honest and more deployment-realistic.

Do not refit on the full training set after selection — the thresholds would shift. Train on the
80%, report on Test+.

---

## Phase 3 — Stage 1: Random Forest

Binary attack/benign. `n_estimators=300`, `n_jobs=-1`, `random_state=42`, no class weighting.
Keep `predict_proba` for the threshold sweep.

Report the standard KDDTest+ table so results are comparable to published work: accuracy,
precision, recall, F1, FPR, ROC-AUC, per-family recall, and the seen/novel breakdown.

**Expected shape of the result** (this drives everything downstream): normal recall ~97%
(FPR ~3%, ≈290 false positives), attack recall ~63% (≈4,700 **false negatives**). The errors are
overwhelmingly false negatives concentrated in R2L and U2R — the families dominated by novel types.
That FN pile is the raw material for stages 2 and 3.

---

## Phase 4 — Stage 2: Isolation Forest

**Trained on normal records only.** This is the single most important implementation detail: an
Isolation Forest fit on all of KDDTrain+ is not an anomaly detector, it is a poorly-specified
classifier, and it inherits exactly the novel-attack blindness we are trying to escape.

`n_estimators=200`, `max_samples=256`, `contamination='auto'`, `random_state=42`.

Use the continuous score, not the built-in binary predict:
```
anomaly_score = -model.score_samples(X)     # higher = more anomalous
flag = anomaly_score > tau_a
```
sklearn's `score_samples` returns higher-is-more-normal; negating gives an intuitive direction and
lets τ_a come from the false-alarm budget rather than the `contamination` parameter.

**Prediction to test:** Isolation Forest should recover a meaningful share of novel **DoS and Probe**
false negatives (those look statistically abnormal) and perform poorly on **R2L** (those look almost
identical to normal traffic in these 41 features — which is *why* the RF misses them). If that
prediction holds, R2L is where the LLM has to earn its place.

---

## Phase 5 — Stage 3: LLM (OpenRouter)

### 5.0 Input pool: a single blind pass over all 22,544 test records

The stated rule is "if **either** stage says normal, send it to the LLM" — i.e. the union
RF-benign ∪ IF-normal, estimated at **~18,500 of 22,544 (~82% of the test set)**.

That pool moves whenever τ_c or τ_a moves. Since Phase 2 sweeps τ_a over a {1, 5, 10, 20}%
false-alarm budget and τ_c across the RF probability range, calling the LLM on the union at one
setting locks the analysis to that setting; every other point needs a fresh API run.

**Therefore: run the LLM blind on all 22,544 records once.** It costs ~18% more than the union at
a single threshold setting, and afterwards every arm at every threshold combination is computed
offline from three saved score vectors — `rf_proba`, `if_score`, `llm_p_attack` — with zero further
API calls. It also enables the non-monotone combination rules in Phase 6 that a cascade cannot
express.

### 5.1 Prompt design
Send **all 41 features as named key–value pairs with categorical strings intact** — `flag: S0`,
`service: ftp`, `num_failed_logins: 3` — unscaled and un-one-hot-encoded. The LLM's only possible
advantage is domain semantics, so do not curate features down to 5–10 as is conventional; that
throws away the entire premise.

Include a **feature glossary** in the system prompt (what `S0`/`REJ`/`RSTO` mean, what
`serror_rate` and `dst_host_srv_count` count, what `root_shell` and `su_attempted` imply).

Constrain output to a schema:
```json
{
  "is_attack": false,
  "p_attack": 0.15,
  "attack_family": null,
  "specific_type": null,
  "evidence": ["logged_in=1", "service=http", "serror_rate=0.0"],
  "explanation": "..."
}
```

`p_attack` must be numeric — the whole override rule is a threshold on it, and a categorical
high/medium/low cannot be swept or calibrated.

### 5.2 Primary arm is blind
The LLM is **not** told what RF or IF decided. Telling it "both models classified this as benign"
primes agreement, and agreement is precisely the failure mode under measurement. The told-variant
is an ablation, not the primary.

### 5.3 OpenRouter engineering
- OpenAI-compatible endpoint, `base_url = https://openrouter.ai/api/v1`, key in `.env`
  as `OPENROUTER_API_KEY`. (Note: this is not the Anthropic SDK path — OpenRouter speaks the
  OpenAI chat-completions shape regardless of which underlying model is selected.)
- **No batch API and no dependable cross-model prompt caching.** Both were assumed in the earlier
  CIC-IDS costing; neither is available here.
- Therefore: **thread-pool concurrency** (8–16 workers) with exponential backoff on 429/5xx, and an
  **on-disk response cache** keyed by `(record_id, prompt_hash, model)`. The cache makes the run
  resumable after a crash and makes re-analysis free.
- `temperature=0`; request `response_format` JSON-schema where the chosen model supports it,
  otherwise force a tool call, otherwise strict-prompt plus a repair-parse fallback.
- Log `prompt_tokens` and `completion_tokens` **separately** — input and output are priced
  differently, often ~5×.
- ~1,200 input / ~200 output tokens per record. At ~1s per call, 10k records sequential is ~3 hours;
  with 12 workers, ~15 minutes.

---

## Phase 6 — Arms

Because every stage can only *add* alerts, the cascade is pure **OR**: the final alert set is the
union of the stages' positive sets. Two consequences:

- **Detection accuracy is independent of cascade order.** Ordering changes only *cost* — how many
  records reach the expensive stage. Report detection metrics from the set algebra, and cost from
  the deployment ordering.
- All seven combinations fall out of one blind LLM pass, computed offline.

| Arm | Alert set | Isolates |
|---|---|---|
| **A** | RF⁺ | classifier baseline |
| **E** | IF⁺ | anomaly detector alone — is the RF necessary? |
| **G** | LLM⁺ | LLM alone — can it detect without any ML? |
| **B** | RF⁺ ∪ IF⁺ | what the anomaly detector adds to the classifier |
| **C** | RF⁺ ∪ LLM⁺ | what the LLM adds to the classifier **alone** |
| **H** | IF⁺ ∪ LLM⁺ | LLM on top of anomaly detection, no supervision |
| **D** | RF⁺ ∪ IF⁺ ∪ LLM⁺ | the full cascade |
| **F** | RF⁺ at τ_c lowered to match D's FPR | **the baseline that must be beaten** |

**Arm C is not optional.** Without it, D cannot distinguish "the LLM adds new detections" from
"the LLM re-finds what Isolation Forest already found." If C's catches are a subset of B's, the
third stage is dead weight.

**Arm F decides whether any of this is worth doing.** Lowering the RF threshold also converts
FN→TP, instantly and for free. The cascade is only interesting if it beats a threshold nudge **at
equal FPR**. A negative result is publishable, but it must be measured.

### Combination rules beyond OR
A blind pass over all records also permits rules the cascade physically cannot express. Compute
these from the same three score vectors:

- **2-of-3 majority vote** — the only rule in which the LLM can *remove* a false positive as well
  as add a detection. This recovers the false-positive-reduction question inside the same run.
- **AND rules** (e.g. RF⁺ ∧ IF⁺) for a high-precision alerting tier.
- **LLM as arbiter** — consult the LLM only where RF and IF disagree; by far the cheapest
  deployment shape, and directly measurable here.

### Ablations
1. **Anchoring** — LLM blind vs LLM told the upstream verdicts.
2. **Anomaly score in prompt** — does handing the LLM `anomaly_score` (and its percentile) help?
   Tests whether the LLM can exploit a numeric signal it cannot compute itself.
3. **Feature budget** — all 41 vs a curated ~12.

---

## Phase 7 — Metrics and analysis

Because the cascade is monotone, **accuracy is the wrong headline**. Report:

- **ΔTPR and ΔFPR as a pair, per stage.** Never one without the other.
- Precision, F1, and a **cost-weighted** metric with the FN:FP cost ratio stated and swept (1:1, 5:1, 10:1).
- **Per-family recall** (DoS/Probe/R2L/U2R) at every stage.
- **Seen vs novel attack type**, at every stage. This is the headline split.
- **Calibration of LLM `p_attack`** — reliability curve + ECE. A threshold on an uncalibrated
  number is not a decision rule.
- **McNemar's test** on paired per-record decisions (A vs B, B vs D, D vs F), plus bootstrap CIs
  on ΔTPR and ΔFPR. Effect sizes are in the hundreds of records; eyeballing is not enough.
- **Decision flip rate** — re-run a sample 3× and measure how often the binary decision changes.
  The reliability of every claim is bounded by this.
- **Cost and latency per stage**, per detection: dollars and seconds per recovered attack.

### 7.1 The complementarity table — the central analysis
Over the RF's ~4,700 false negatives on KDDTest+:

| | LLM says attack | LLM says benign |
|---|---|---|
| **IF flags anomalous** | both catch | IF only |
| **IF says normal** | **LLM only** | neither |

Split this by seen vs novel type, and by family. This single table answers the actual scientific
question behind the architecture: are these three detectors complementary, or redundant? The
"LLM only" cell is the entire justification for stage 3.

---

## Phase 8 — Risks

1. **The signal may not be in the features.** R2L records look near-identical to normal traffic in
   these 41 columns — that is *why* the RF misses them. If the discriminating information is absent,
   no model recovers it and the answer is "the LLM can't either." Publishable, but know it early.
   → **Mitigated by the Phase 9 pilot.**
2. **IF and the LLM may fail in the same place.** Both may handle DoS/Probe and both may miss R2L,
   making stage 3 redundant. The complementarity table surfaces this immediately.
3. **False-alarm flood.** ~9,400 true negatives reach stage 3. A 5% LLM false-alarm rate creates
   ~470 new FPs, which can swamp the recoveries. Hence the τ_l sweep rather than a fixed 0.5.
4. **No batching on OpenRouter** — cost and wall-clock are higher than a batch-API design.
   Mitigated by concurrency + response cache.

---

## Phase 9 — Build order

| Step | Deliverable | Gate |
|---|---|---|
| 0 | Load, preprocess, verify counts | Test+ = 22,544; family counts match Phase 0 exactly |
| 1 | RF + full KDDTest+ report | accuracy ≈ 77–82%. **If ~99%, stop — `difficulty` is leaking** |
| 2 | IF (normal-only) + τ_a sweep + Arm B | quantify FN recovery vs new FPs |
| 3 | **LLM pilot on ~50 records** | 25 obvious DoS (`flag=S0`, `serror_rate=1.0`) + 25 R2L FNs. If it can't nail the DoS, fix the prompt before spending anything |
| 4 | Full LLM run, cached | resumable, concurrent |
| 5 | Arms A–F + ablations | |
| 6 | Metrics, complementarity table, stats, writeup | |

Step 3 is a hard gate. It costs cents and can save the whole budget.

---

## Reproducibility checklist

- [ ] `random_state=42` on RF, IF, and the train/validation split
- [ ] `difficulty` dropped — assert it is absent from the feature matrix
- [ ] Encoder fit on train only, with `handle_unknown='ignore'`
- [ ] Feature name list persisted and asserted at inference
- [ ] IF trained on normal rows only — assert the training set contains zero attacks
- [ ] All three thresholds set on validation, never on Test+
- [ ] KDDTest+ evaluated once, at the end
- [ ] LLM `temperature=0`, prompt text versioned in the repo, responses cached to disk
- [ ] Input and output tokens logged separately
- [ ] Every arm's per-record decisions saved, so metrics are recomputable without re-running anything

---

## Open decisions

1. ~~LLM input pool~~ — **resolved**: single blind pass over all 22,544 (§5.0).
2. ~~`snmpgetattack` / `httptunnel` family assignment~~ — **resolved by arithmetic** (§1.4).
3. **OpenRouter model and budget ceiling** — open. Decided at build step 3, informed by the pilot.
   Full-pass volume is ~27M input / ~4.5M output tokens.
4. **LLM attack-naming granularity** — 4 families as the scored metric, with free-text specific
   type collected and scored qualitatively (recommended), or families only.
