# A dedicated long/short classifier, compared with "regression + cutoff" on the Explore page (offline, from the project root):
#   .venv/bin/python app/predictor/build_long.py        (after build.py; ~15 min)
# Owner: Yuchen Huang.
# Why: in training/smote_check.py a LightGBM trained directly on the long/short label beat the regression score by ~0.026 AUC on all
# 10 splits. Here: same inputs and the same 5 folds as build.py (GroupKFold by prompt), one classifier per definition of "long"
# (longest 50 / 25 / 10% of answers for each LLM, cutoff taken from the training folds only), out-of-fold probabilities saved to
# data/long_clf.parquet. Settings = the regression model's (not tuned separately for classification).
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent / "data"
D = ROOT / "data/ml_energy_benchmark_v3/derived"; TR = ROOT / "training/results"
T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)
TOPS = [50, 25, 10]


def normalize(p):
    if p.startswith("["):
        try: return "\n".join(str(t) for t in json.loads(p))
        except ValueError: pass
    return p


df = pd.read_parquet(D / "requests_text.parquet").reset_index(drop=True)
df["text"] = df.prompt.map(normalize); df["pid"] = df.prompt.astype("category").cat.codes
models = sorted(df.model_id.unique()); archs = sorted(df.architecture.unique()); precs = sorted(df.precision.unique())
best = json.load(open(TR / "main/params.json"))["chosen"]["LightGBM (TF-IDF)"]; DIM = best["dim"]
P = dict(n_estimators=best["n_estimators"], learning_rate=best["learning_rate"], num_leaves=best["num_leaves"],
         min_child_samples=best["min_child_samples"], random_state=0, verbose=-1)
replay = pd.read_parquet(OUT / "replay.parquet")


def dense(z, S):
    return np.column_stack([z.model_id.map({m: i for i, m in enumerate(models)}), z.architecture.map({a: i for i, a in enumerate(archs)}),
                            z.precision.map({p: i for i, p in enumerate(precs)}), z.total_params, z.active_params, z.input_len, np.log1p(z.input_len), S])


prob = {t: np.zeros(len(df)) for t in TOPS}; fold = np.zeros(len(df), int)
for f, (tr, te) in enumerate(GroupKFold(5).split(df, groups=df.pid)):
    a, b = df.iloc[tr], df.iloc[te]; fold[te] = f
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(a.text)
    svd = TruncatedSVD(DIM, random_state=0).fit(vec.transform(a.text))
    Xa, Xb = dense(a, svd.transform(vec.transform(a.text))), dense(b, svd.transform(vec.transform(b.text)))
    for top in TOPS:
        thr = a.groupby("model_id").output_len.quantile(1 - top / 100)
        ya = a.output_len.values > a.model_id.map(thr).values
        m = lgb.LGBMClassifier(**P).fit(Xa, ya, categorical_feature=[0, 1, 2])
        prob[top][te] = m.predict_proba(Xb)[:, 1]
    log(f"fold {f} done")
assert (fold == replay.fold.values).all(), "folds must match build.py"

out = pd.DataFrame({f"p{t}": prob[t] for t in TOPS}); out.to_parquet(OUT / "long_clf.parquet", index=False)
for top in TOPS:   # same labels as core.long_requests: cutoff from the other folds
    cut = np.zeros(len(df))
    for f in range(5):
        thr = df[fold != f].groupby("model_id").output_len.quantile(1 - top / 100); cut[fold == f] = df.model_id[fold == f].map(thr).values
    pos = df.output_len.values > cut
    reg = np.log1p(replay.pred_ml.values) - np.log1p(cut)
    log(f"longest {top}%: AUC regression {roc_auc_score(pos, reg):.3f}, classifier {roc_auc_score(pos, prob[top]):.3f}")
