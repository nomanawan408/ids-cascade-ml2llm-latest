# CIC-IDS → ML Classifier → LLM: Step-by-Step Implementation Guide

A practical, end-to-end walkthrough for building and evaluating an intrusion-detection
pipeline that combines a traditional ML classifier with an LLM explanation/identification layer.

**Pipeline:** `Network flow → ML classifier → predicted attack class → LLM API → human-readable attack name + explanation`

---

## Phase 0 — Environment & Project Setup

### 0.1 Create an isolated environment
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install --upgrade pip
pip install numpy pandas scikit-learn xgboost lightgbm \
            imbalanced-learn matplotlib seaborn joblib \
            openai anthropic python-dotenv tqdm
```

### 0.2 Suggested project structure
```
ids-ml-llm/
├── data/
│   ├── raw/              # original CIC-IDS CSVs
│   └── processed/        # cleaned / split parquet files
├── models/              # saved ML models + encoders
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── llm_layer.py
├── results/             # metrics, confusion matrices, plots
├── notebooks/
└── .env                 # API keys (never commit this)
```

### 0.3 Store secrets safely
Put API keys in `.env`, never in code:
```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
```
Add `.env`, `data/raw/`, and `models/` to `.gitignore`.

---

## Phase 1 — Dataset Preparation

CIC-IDS2017 ships as **8 CSV files** (one per capture session), totalling ~2.8M flow records.
CIC-IDS2018 is larger and split similarly. Both share the same feature schema (~78–80 features).

### 1.1 Known gotchas (read this before anything else)
These are the issues that silently break most CIC-IDS projects:

- **Leading whitespace in column names.** Many columns are named like `" Flow Duration"`. Strip them first.
- **Infinite values.** `Flow Bytes/s` and `Flow Packets/s` contain `inf` (division by zero when duration = 0).
- **NaN values.** Same two columns mainly, plus scattered NaNs.
- **Duplicate rows.** Large numbers of exact duplicates inflate accuracy.
- **Inconsistent label spelling** across files (e.g. `Web Attack – Brute Force` uses a non-ASCII dash).
- **Severe class imbalance.** BENIGN dominates; some attacks (Heartbleed, Infiltration) have only a handful of samples.
- **Data-leakage features.** Some flow identifiers (source/destination IP, ports, timestamps, Flow ID) can leak the label and won't generalize — drop them for a realistic model.

> Consider the **cleaned/improved CIC-IDS2017** (Engelen et al., 2021) if you want fewer labeling artifacts. Cite whichever version you use.

### 1.2 Load and merge the files
```python
import pandas as pd, glob, os

files = glob.glob("data/raw/*.csv")
dfs = []
for f in files:
    df = pd.read_csv(f, low_memory=False)
    df.columns = df.columns.str.strip()          # fix leading spaces
    dfs.append(df)
data = pd.concat(dfs, ignore_index=True)
print(data.shape)
print(data['Label'].value_counts())
```

### 1.3 Clean missing / infinite values
```python
import numpy as np

# Replace inf with NaN, then handle
data.replace([np.inf, -np.inf], np.nan, inplace=True)

# Option A: drop rows with NaN (simple, acceptable given dataset size)
data.dropna(inplace=True)

# Option B: impute (median) — use if you can't afford to lose rows
# data.fillna(data.median(numeric_only=True), inplace=True)

# Remove exact duplicates
data.drop_duplicates(inplace=True)
```

### 1.4 Remove irrelevant / leakage-prone columns
```python
drop_cols = [c for c in
    ['Flow ID','Source IP','Src IP','Destination IP','Dst IP',
     'Source Port','Src Port','Destination Port','Dst Port',
     'Timestamp','Protocol']            # keep Protocol only if you want it
    if c in data.columns]
data.drop(columns=drop_cols, inplace=True)
```
> Keeping **Destination Port** can boost accuracy but is arguably leakage for PortScan detection.
> Document whichever choice you make — it's a defensible research decision either way.

### 1.5 Also drop constant / zero-variance columns
```python
nunique = data.nunique()
const_cols = nunique[nunique <= 1].index.tolist()
data.drop(columns=const_cols, inplace=True)
```

### 1.6 Encode labels
Create **two** label columns so you can run both tasks from one cleaned file:
```python
# Normalize label strings first (fix the non-ASCII dash etc.)
data['Label'] = data['Label'].str.strip().str.replace('–','-', regex=False)

# Binary label
data['Label_binary'] = (data['Label'] != 'BENIGN').astype(int)   # 0 = benign, 1 = attack

# Group fine-grained labels into coarse attack families (recommended for multiclass)
family_map = {
    'BENIGN':'BENIGN',
    'DoS Hulk':'DoS','DoS GoldenEye':'DoS','DoS slowloris':'DoS','DoS Slowhttptest':'DoS',
    'DDoS':'DDoS',
    'PortScan':'PortScan',
    'FTP-Patator':'BruteForce','SSH-Patator':'BruteForce',
    'Bot':'Botnet',
    'Web Attack - Brute Force':'WebAttack','Web Attack - XSS':'WebAttack','Web Attack - Sql Injection':'WebAttack',
    'Infiltration':'Infiltration','Heartbleed':'Heartbleed',
}
data['Label_family'] = data['Label'].map(family_map).fillna(data['Label'])

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
data['Label_multiclass'] = le.fit_transform(data['Label_family'])

import joblib
joblib.dump(le, "models/label_encoder.pkl")   # you'll need this to decode predictions
```

### 1.7 Save the cleaned dataset
```python
data.to_parquet("data/processed/cleaned.parquet", index=False)
```
Parquet is much faster and smaller than CSV for re-loading.

---

## Phase 2 — Define the Classification Tasks

You run the *same* pipeline twice:

1. **Binary:** `Benign vs Attack` — target = `Label_binary`. Start here; it's the easiest sanity check.
2. **Multiclass:** `DoS, DDoS, PortScan, BruteForce, Botnet, WebAttack, …` — target = `Label_multiclass`.

Keep the feature matrix `X` identical across both so results are comparable.

```python
feature_cols = [c for c in data.columns
                if c not in ['Label','Label_binary','Label_family','Label_multiclass']]
X = data[feature_cols]
y_bin = data['Label_binary']
y_multi = data['Label_multiclass']
```

---

## Phase 3 — Split, Balance, and Scale

**Order matters:** split *first*, then fit the scaler and any resampling **only on the training set**.
Doing it the other way round leaks test information and inflates your scores.

### 3.1 Stratified train/test split
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y_multi, test_size=0.2, random_state=42, stratify=y_multi)
```
Use the **same `random_state`** for every model so the comparison is fair.

### 3.2 Normalize / standardize
Tree models (RF, XGBoost, LightGBM) don't need scaling. **SVM does.** Fit on train only:
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s  = scaler.transform(X_test)
joblib.dump(scaler, "models/scaler.pkl")
```

### 3.3 Handle class imbalance (training data only)
Pick one strategy and apply it consistently:

- **Class weights** (simplest, no synthetic data): `class_weight='balanced'` in RF/SVM; `scale_pos_weight` in XGBoost (binary).
- **SMOTE** oversampling of minority classes:
```python
from imblearn.over_sampling import SMOTE
sm = SMOTE(random_state=42)
X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)
```
- **Undersampling** the majority (BENIGN) if memory is tight.

> For tiny classes (Heartbleed, Infiltration) SMOTE can overfit. Report results **with and without**
> resampling so you can see its true effect — that itself is a nice finding for the writeup.

---

## Phase 4 — Train 2–4 ML Models

Train each on the **same split**. Time both training and inference (you'll report these).

```python
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

def train_and_time(model, Xtr, ytr):
    t0 = time.time()
    model.fit(Xtr, ytr)
    return model, time.time() - t0

models = {}

# Random Forest (no scaling needed)
rf = RandomForestClassifier(n_estimators=200, n_jobs=-1,
                            class_weight='balanced', random_state=42)
models['RandomForest'], t = train_and_time(rf, X_train, y_train)

# XGBoost
xgb = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1,
                    tree_method='hist', n_jobs=-1, random_state=42)
models['XGBoost'], t = train_and_time(xgb, X_train, y_train)

# LightGBM
lgbm = LGBMClassifier(n_estimators=300, num_leaves=64,
                      class_weight='balanced', n_jobs=-1, random_state=42)
models['LightGBM'], t = train_and_time(lgbm, X_train, y_train)

# SVM — use SCALED data; subsample if training is too slow on millions of rows
svm = SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=42)
models['SVM'], t = train_and_time(svm, X_train_s, y_train)   # note: scaled input
```

> **SVM on the full dataset is very slow** (RBF SVM scales poorly past ~100k rows).
> Either train it on a stratified subsample or drop it in favour of a linear SVM (`LinearSVC`).
> Note this limitation explicitly — it's a legitimate practical finding.

Save every model:
```python
for name, m in models.items():
    joblib.dump(m, f"models/{name}.pkl")
```

---

## Phase 5 — Evaluate the ML Models

Compute the full metric suite for each model. For imbalanced IDS data, **macro-F1** and
**minority-class recall** matter far more than raw accuracy.

```python
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, roc_auc_score, accuracy_score)
import numpy as np

def evaluate(model, Xte, yte, scaled=False):
    Xin = X_test_s if scaled else X_test
    t0 = time.time(); y_pred = model.predict(Xin); infer_t = time.time()-t0
    print("Accuracy :", accuracy_score(yte, y_pred))
    print("Macro-F1 :", f1_score(yte, y_pred, average='macro'))
    print("Weighted-F1:", f1_score(yte, y_pred, average='weighted'))
    print("Inference time (s):", infer_t)
    print(classification_report(yte, y_pred,
          target_names=le.classes_, digits=4))
    return y_pred, infer_t

for name, m in models.items():
    print("="*40, name)
    evaluate(m, X_test, y_test, scaled=(name=='SVM'))
```

### 5.1 Confusion matrix (per model)
```python
import seaborn as sns, matplotlib.pyplot as plt
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
plt.savefig("results/confusion_rf.png", dpi=150)
```

### 5.2 ROC-AUC
- **Binary task:** straightforward with `predict_proba(...)[:,1]`.
- **Multiclass:** use `roc_auc_score(y_test, model.predict_proba(X_test), multi_class='ovr', average='macro')`.

### 5.3 Build a comparison table
Collect everything into one dataframe so model selection is evidence-based:

| Model | Accuracy | Macro-F1 | Weighted-F1 | Min-class recall | Train time | Infer time |
|-------|----------|----------|-------------|------------------|-----------|-----------|
| RandomForest | … | … | … | … | … | … |
| XGBoost | … | … | … | … | … | … |
| LightGBM | … | … | … | … | … | … |
| SVM | … | … | … | … | … | … |

---

## Phase 6 — Select the Best ML Model

Choose on **macro-F1 + minority-class recall**, not accuracy alone (a model that predicts BENIGN
for everything can score 80%+ accuracy while missing every attack).

Also weigh **inference latency** — an IDS runs in near-real-time, so a model that's 0.5% more
accurate but 20× slower may be the wrong choice. Document your reasoning.

Save the winner as the canonical model:
```python
best = models['XGBoost']              # example
joblib.dump(best, "models/best_model.pkl")
```

---

## Phase 7 — Generate ML Predictions

For each flow, output the predicted class **and** the probability (you'll feed both to the LLM).
```python
import joblib, numpy as np
model = joblib.load("models/best_model.pkl")
le    = joblib.load("models/label_encoder.pkl")

def predict_flow(x_row):                       # x_row: 1×n feature vector (DataFrame row)
    proba = model.predict_proba(x_row)[0]
    idx   = int(np.argmax(proba))
    return {
        "predicted_class": le.inverse_transform([idx])[0],
        "confidence": float(proba[idx]),
        "class_probabilities": dict(zip(le.classes_, proba.round(4)))
    }
```
Example output:
```json
{"predicted_class": "DoS", "confidence": 0.94}
```

---

## Phase 8 — Build the LLM Layer

The LLM turns the ML output + flow characteristics into a human-readable attack name and explanation.

### 8.1 Design the prompt
Give the LLM structure, constraints, and a required output format. **Constrain it to the known
attack families** to reduce hallucination, and ask for JSON so you can parse it.

```python
import os, json
from openai import OpenAI            # or: from anthropic import Anthropic
from dotenv import load_dotenv
load_dotenv()
client = OpenAI()

ATTACK_FAMILIES = ["BENIGN","DoS","DDoS","PortScan","BruteForce",
                   "Botnet","WebAttack","Infiltration","Heartbleed"]

SYSTEM = (
    "You are a network-security analyst assistant. Given an ML model's prediction and "
    "network-flow features, identify the most likely attack type. Only choose from the "
    f"provided attack families: {ATTACK_FAMILIES}. If evidence is weak, say so. "
    "Respond ONLY with valid JSON, no prose, no markdown."
)

def build_user_prompt(pred, flow_features):
    feats = "\n".join(f"- {k}: {v}" for k, v in flow_features.items())
    return f"""ML Prediction: {pred['predicted_class']}
Confidence: {pred['confidence']*100:.0f}%
Flow features:
{feats}

Return JSON with keys:
  "attack_name"  (one of the allowed families),
  "explanation"  (2-3 sentences, plain language),
  "confidence"   ("high" | "medium" | "low"),
  "agrees_with_ml" (true/false)"""
```

### 8.2 Call the API (with retry + JSON parsing)
```python
import time

def llm_identify(pred, flow_features, model="gpt-4o-mini", retries=3):
    prompt = build_user_prompt(pred, flow_features)
    for attempt in range(retries):
        try:
            t0 = time.time()
            resp = client.chat.completions.create(
                model=model,
                temperature=0,                      # low temp → consistency
                response_format={"type": "json_object"},
                messages=[{"role":"system","content":SYSTEM},
                          {"role":"user","content":prompt}],
            )
            latency = time.time() - t0
            out = json.loads(resp.choices[0].message.content)
            out["_latency_s"] = latency
            out["_tokens"] = resp.usage.total_tokens
            return out
        except Exception as e:
            if attempt == retries-1: raise
            time.sleep(2**attempt)                  # exponential backoff
```

### 8.3 Wire it together
```python
def full_pipeline(x_row, feature_dict):
    pred = predict_flow(x_row)
    llm  = llm_identify(pred, feature_dict)
    return {"ml": pred, "llm": llm}
```
Example LLM output:
```json
{"attack_name":"DoS",
 "explanation":"The flow shows high packet volume with short duration and elevated bytes/s, consistent with a resource-exhaustion denial-of-service attack.",
 "confidence":"high","agrees_with_ml":true}
```

> **Set `temperature=0`** for reproducibility, and use `response_format=json_object` (OpenAI)
> or explicit "respond only in JSON" instructions (Anthropic) so parsing stays reliable.
> Feed only the **most informative** features (5–10), not all 78 — it's cheaper and clearer.

---

## Phase 9 — Compare ML-only vs ML+LLM

Run both approaches over the **same held-out test sample** (use a manageable subset for the LLM
runs — a few thousand flows — to control cost).

- **Approach A (ML only):** `flow → ML → attack class` (already have predictions from Phase 7).
- **Approach B (ML + LLM):** `flow → ML → LLM → attack name + explanation`.

```python
sample = X_test.sample(2000, random_state=42)   # cost-controlled LLM eval set
records = []
for idx, row in sample.iterrows():
    feat_dict = {k: row[k] for k in TOP_FEATURES}     # curated 5-10 features
    res = full_pipeline(row.to_frame().T, feat_dict)
    records.append({
        "true": le.inverse_transform([y_test.loc[idx]])[0],
        "ml_pred": res["ml"]["predicted_class"],
        "ml_conf": res["ml"]["confidence"],
        "llm_pred": res["llm"]["attack_name"],
        "llm_conf": res["llm"]["confidence"],
        "latency": res["llm"]["_latency_s"],
        "tokens": res["llm"]["_tokens"],
    })
import pandas as pd
comp = pd.DataFrame(records)
comp.to_csv("results/ml_vs_mllm.csv", index=False)
```

---

## Phase 10 — Evaluate the LLM Stage

From the `comp` dataframe compute:

- **Attack-name accuracy** — `(comp.llm_pred == comp.true).mean()`
- **Agreement with ground truth** — same as above, plus confusion matrix on `llm_pred`.
- **Precision / Recall / F1** — `classification_report(comp.true, comp.llm_pred)`.
- **Hallucination / error rate** — fraction of `llm_pred` values **outside** the allowed families,
  plus fraction where the LLM invented an unsupported name.
- **API latency** — `comp.latency.describe()` (mean, p95).
- **API cost** — `comp.tokens.sum()` × price-per-token for your model.
- **Consistency** — send the *same* flow N times (temperature 0 and > 0) and measure how often the
  answer changes:
```python
def consistency_check(x_row, feat_dict, n=5):
    outs = [llm_identify(predict_flow(x_row), feat_dict)["attack_name"] for _ in range(n)]
    return len(set(outs)) == 1, outs      # True = fully consistent
```

---

## Phase 11 — Robustness Testing

Deliberately probe the LLM under stress. Bucket your test flows and measure LLM accuracy in each:

1. **High ML confidence** (`ml_conf > 0.9`) — does the LLM just echo ML, or add value?
2. **Low ML confidence** (`ml_conf < 0.6`) — does the LLM correct or compound the uncertainty?
3. **Incorrect ML prediction** (`ml_pred != true`) — critical test: can the LLM catch ML mistakes
   from the raw flow features, or does it blindly trust the ML label?
4. **Similar/confusable classes** — e.g. DoS vs DDoS, PortScan vs Botnet scanning. Pull flows where
   these classes are commonly confused (from the confusion matrix) and check LLM behaviour.

```python
buckets = {
  "high_conf":  comp[comp.ml_conf > 0.9],
  "low_conf":   comp[comp.ml_conf < 0.6],
  "ml_wrong":   comp[comp.ml_pred != comp.true],
}
for name, b in buckets.items():
    if len(b):
        acc = (b.llm_pred == b.true).mean()
        print(f"{name:12s} n={len(b):5d}  LLM acc={acc:.3f}")
```

> The **`ml_wrong` bucket is the heart of your research question**: does adding an LLM recover
> errors the ML model makes, or does the LLM inherit them? Report this clearly.

---

## Phase 12 — Final Analysis

Bring it together into a comparison across every dimension:

| Dimension | ML only | ML + LLM |
|-----------|---------|----------|
| Classification accuracy / macro-F1 | … | … |
| Minority-class recall | … | … |
| Computational cost | low (local) | + API cost/tokens |
| Inference latency | ms | + network round-trip (100s of ms–seconds) |
| Interpretability | class label only | natural-language explanation |
| Robustness (ml-wrong recovery) | n/a | … |
| Practical usefulness for an IDS | … | … |

**Points worth discussing in the writeup:**
- The LLM's value is usually **interpretability**, not raw accuracy — quantify that trade-off.
- Latency/cost make per-flow LLM calls impractical at line rate; a realistic deployment triages
  (LLM only on low-confidence or high-severity alerts). You can propose this as future work.
- Note whether the LLM ever *fixes* ML errors vs merely rephrasing them.
- Be honest about limitations: SVM scalability, imbalance handling, dataset labeling artifacts,
  and the fact that LLM output can vary run-to-run.

---

## Reproducibility Checklist

- [ ] Fixed `random_state=42` everywhere (split, models, SMOTE).
- [ ] Scaler and label encoder saved and reused for inference.
- [ ] Same train/test split across all models.
- [ ] Preprocessing fit on **train only**.
- [ ] LLM `temperature=0`, prompt version recorded.
- [ ] All metrics, plots, and the `ml_vs_mllm.csv` saved under `results/`.
- [ ] Dataset version (2017 / 2018 / cleaned) cited.

---

## Suggested Build Order (if you want a fast first end-to-end pass)

1. Phase 0–1 on a **single** CSV file first (faster iteration).
2. Binary classification with RandomForest only → confirm the pipeline runs end-to-end.
3. Add the LLM layer on ~20 sample flows → confirm prompt + parsing work.
4. Only then scale up: all files, all models, multiclass, full evaluation, robustness tests.

This gets you a working skeleton in an afternoon, then you deepen each phase.
