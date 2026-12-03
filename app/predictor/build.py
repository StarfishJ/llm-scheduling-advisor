# Build everything the predictor service serves (offline, run from the project root):
#   .venv/bin/python app/predictor/build.py
# Owner: Yuchen Huang.
# 1. The final model: LightGBM on TF-IDF (+SVD summary), the LLM and the prompt length, with the settings chosen by grid search in
#    training/ (training/results/main/params.json). Inputs are only what a server knows for a typed prompt (no task, no server settings).
# 2. Out-of-fold predictions for every request (5-fold GroupKFold by prompt, so no prompt is predicted by a model that saw it):
#    they give the 80% range, the long-request analysis, and the length estimates the scheduler service replays.
#    Also the "lookup by task" estimate (mean length for this LLM and request type) and the "always the average" estimate.
# 3. Refit on all data and save data/predictor.joblib.
# 4. Final accuracy tables from training/results (10 nested repeated holdouts) -> data/accuracy.parquet, data/accuracy_by_task.parquet.
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb, joblib
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/ml_energy_benchmark_v3/derived"; TR = ROOT / "training/results"; OUT = Path(__file__).resolve().parent / "data"
T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def normalize(p):
    # chat prompts are JSON lists of turns; GPQA and code prompts are plain strings
    if p.startswith("["):
        try: return "\n".join(str(t) for t in json.loads(p))
        except ValueError: pass
    return p


df = pd.read_parquet(D / "requests_text.parquet").reset_index(drop=True)
df["text"] = df.prompt.map(normalize); df["chars"] = df.text.str.len(); df["pid"] = df.prompt.astype("category").cat.codes
y = np.log1p(df.output_len.values)
models = sorted(df.model_id.unique()); archs = sorted(df.architecture.unique()); precs = sorted(df.precision.unique())
meta = df.groupby("model_id")[["architecture", "precision", "total_params", "active_params"]].first()
best = json.load(open(TR / "main/params.json"))["chosen"]["LightGBM (TF-IDF)"]
P = dict(n_estimators=best["n_estimators"], learning_rate=best["learning_rate"], num_leaves=best["num_leaves"],
         min_child_samples=best["min_child_samples"], objective="l1", random_state=0, verbose=-1)
DIM = best["dim"]
log(f"final settings: {P | {'svd_dim': DIM}}")


def dense(z, S):
    return np.column_stack([z.model_id.map({m: i for i, m in enumerate(models)}), z.architecture.map({a: i for i, a in enumerate(archs)}),
                            z.precision.map({p: i for i, p in enumerate(precs)}), z.total_params, z.active_params, z.input_len, np.log1p(z.input_len), S])


def fit(a):
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(a.text)
    svd = TruncatedSVD(DIM, random_state=0).fit(vec.transform(a.text))
    gbm = lgb.LGBMRegressor(**P).fit(dense(a, svd.transform(vec.transform(a.text))), np.log1p(a.output_len.values), categorical_feature=[0, 1, 2])
    return vec, svd, gbm


predict = lambda m, z: m[2].predict(dense(z, m[1].transform(m[0].transform(z.text))))

# ---- 2. out-of-fold estimates for every request
oof = np.zeros(len(df)); look = np.zeros(len(df)); mean = np.zeros(len(df)); fold = np.zeros(len(df), int)
for f, (tr, te) in enumerate(GroupKFold(5).split(df, groups=df.pid)):
    a, b = df.iloc[tr], df.iloc[te]
    oof[te] = predict(fit(a), b); fold[te] = f
    m2 = a.groupby(["model_id", "task"]).output_len.mean(); mean[te] = a.output_len.mean()
    look[te] = [m2.get((m, t), a.output_len.mean()) for m, t in zip(b.model_id, b.task)]
    log(f"fold {f}: within 2x {np.mean(np.abs(oof[te] - y[te]) < np.log(2)):.3f}, log-MAE {np.mean(np.abs(oof[te] - y[te])):.3f}")
log(f"out-of-fold: within 2x {np.mean(np.abs(oof - y) < np.log(2)):.3f}, log-MAE {np.mean(np.abs(oof - y)):.3f}")
# "always the average" is one constant: the per-fold means differ slightly, which would invent an ordering between requests
replay = pd.DataFrame(dict(model_id=df.model_id.astype(str), task=df.task.astype(str), output_len=df.output_len, input_len=df.input_len,
                           pred_ml=np.expm1(oof), pred_lookup=look, pred_mean=df.output_len.mean(), fold=fold, pid=df.pid))
replay.to_parquet(OUT / "replay.parquet", index=False)

# 80% range: per-LLM 10th/90th percentile of the out-of-fold log error, so the band reflects how wrong the model really was
err = pd.Series(y - oof).groupby(df.model_id.values)
q = pd.DataFrame({"lo": err.quantile(0.1), "hi": err.quantile(0.9)})
cover = np.mean([(lo <= e <= hi) for e, lo, hi in zip(y - oof, df.model_id.map(q.lo), df.model_id.map(q.hi))])
log(f"80% range covers {cover:.1%} of out-of-fold requests; median width x{np.exp(q.hi - q.lo).median():.1f}")

# Expected tokens for time/energy budgets: the model predicts a typical (median-like) length and pulls extremes toward the middle,
# so summed over many requests it gives only ~78% of the real tokens. Per-LLM factor = sum of true / sum of predicted (out-of-fold);
# checked by cross-fitting (factor from the other folds): totals become 100% of actual. Ordering is unchanged, so scheduling is not
# affected (proposal_checks/aging_calibration_check.py: aging gives the same latency with or without it).
tot = replay.groupby("model_id")[["output_len", "pred_ml"]].sum(); scale = (tot.output_len / tot.pred_ml).to_dict()
log(f"expected-tokens factor per LLM: median {np.median(list(scale.values())):.2f}")

# ---- 3. final model on all data
# input tokens from characters: each LLM's median tokens-per-character ratio. A fitted line (slope + intercept) went negative for
# short prompts on LLMs that only saw long reasoning prompts; on held-out prompts the ratio's log error is 0.33 vs 1.31 under 200 chars.
# Kept for reference only: the app now counts input tokens with each LLM's own tokenizer (build_tokenizers.py).
tok = {m: float((g.input_len / g.chars).median()) for m, g in df.groupby("model_id")}
final = fit(df)
uniq = df.drop_duplicates("pid")[["pid", "text"]].reset_index(drop=True)
lengths = df.pivot_table(index="pid", columns="model_id", values="output_len", aggfunc="first")
joblib.dump(dict(vec=final[0], svd=final[1], gbm=final[2], models=models, archs=archs, precs=precs, meta=meta, q=q, tok=tok, scale=scale, settings=P | {"svd_dim": DIM},
                 dist={m: np.sort(g.output_len.values) for m, g in df.groupby("model_id")},
                 uniq_text=uniq.text.str.slice(0, 400).tolist(), uniq_tfidf=final[0].transform(uniq.text),
                 lengths=lengths.reindex(uniq.pid).reset_index(drop=True)), OUT / "predictor.joblib", compress=3)
log("saved", OUT / "predictor.joblib")

# ---- 4. final accuracy: the 10 nested repeated holdouts from training/ (each model scored on test prompts it never saw)
reps = sorted(p for p in TR.glob("repeat_*_small") if (p / "test_preds.parquet").exists())
task = df.task.astype(str).values; rows, by_task = [], []
for i, p in enumerate(reps):
    Q = pd.read_parquet(p / "test_preds.parquet"); yy = Q.y.values; tt = task[Q.row.values]
    for m in [c for c in Q.columns if c not in ("y", "row")]:
        e = np.abs(Q[m].values - yy)
        rows.append(dict(split=i, model=m, log_mae=e.mean(), within2x=np.mean(e < np.log(2))))
        for t in np.unique(tt): by_task.append(dict(split=i, model=m, task=t, log_mae=e[tt == t].mean(), within2x=np.mean(e[tt == t] < np.log(2))))
A = pd.DataFrame(rows).groupby("model", sort=False).agg(log_mae=("log_mae", "mean"), log_mae_sd=("log_mae", "std"), within2x=("within2x", "mean")).reset_index()
A["splits"] = len(reps); A.to_parquet(OUT / "accuracy.parquet", index=False)
pd.DataFrame(by_task).groupby(["model", "task"], sort=False)[["log_mae", "within2x"]].mean().reset_index().to_parquet(OUT / "accuracy_by_task.parquet", index=False)
log(f"accuracy over {len(reps)} splits:\n" + A.sort_values("log_mae").round(3).to_string(index=False))
