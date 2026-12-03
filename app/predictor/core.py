# Predictor service logic (owner: Yuchen Huang). Everything about answer-length prediction:
#   - predict a typed prompt on several LLMs (final LightGBM model), with an 80% range and similar real prompts
#   - the replay set: real requests with out-of-fold length estimates, which the scheduler service simulates
#   - Explore tables: answer lengths, final accuracy (10 nested repeated holdouts), spotting long requests
# All files in data/ are built by build.py.
import time
from functools import lru_cache
from pathlib import Path
import hashlib, json, os
import numpy as np, pandas as pd, joblib
from tokenizers import Tokenizer
from sklearn.metrics import roc_auc_score, roc_curve

DATA = Path(__file__).parent / "data"
TASKS = ["lm-arena-chat", "gpqa", "sourcegraph-fim"]
DEFAULT_MODELS = ["Qwen/Qwen3-32B", "meta-llama/Llama-3.1-8B-Instruct", "deepseek-ai/DeepSeek-V3.1", "google/gemma-3-27b-it", "openai/gpt-oss-120b"]   # gemma: in LMArena too, so its real answers show for LMArena prompts
SHIFTS = np.linspace(-3, 2, 201)           # candidate thresholds on log(predicted / cutoff)
RATIOS = [0.5, 1, 2, 3, 5, 7, 10, 15, 20]  # FN:FP cost ratios for the sweep


@lru_cache(None)
def model():
    return joblib.load(DATA / "predictor.joblib")


@lru_cache(None)
def replay_table():
    return pd.read_parquet(DATA / "replay.parquet")


@lru_cache(None)
def tokenizer_info():
    """Each LLM's own tokenizer file (data/tokenizers.json, built by build_tokenizers.py) and the start-token offset that makes our
    count match ML.ENERGY's recorded input_len. An LLM without one is not offered for typed prompts: no guessing from characters."""
    f = DATA / "tokenizers.json"
    info = json.load(open(f)) if f.exists() else {}
    return {m: (v["file"], v["offset"]) for m, v in info.items()}


# A tokenizer is loaded the first time one of its LLMs is asked for, and at most 6 stay in memory (a page compares up to 6 LLMs):
# all 10 at once take about 550 MB, too much next to the other services on a small server such as Streamlit Community Cloud.
@lru_cache(maxsize=int(os.environ.get("TOKENIZERS_IN_MEMORY", 6)))
def _tokenizer(file):
    return Tokenizer.from_file(str(DATA / "tokenizers" / file))


def can_predict(m): return m in tokenizer_info()


def prompt_key(text):
    """Identify a prompt regardless of spacing and line breaks (used to find it among the recorded LMArena answers)."""
    return hashlib.sha1(" ".join(text.split()).encode()).hexdigest()[:16]


@lru_cache(None)
def arena():
    """Recorded LMArena answer lengths of prompts the model never saw (build_arena.py): {prompt key: {LLM: [tokens, ...]}}."""
    f = DATA / "arena.parquet"
    if not f.exists(): return {}
    out = {}
    for k, m, n in pd.read_parquet(f).itertuples(index=False):
        out.setdefault(k, {}).setdefault(m, []).append(int(n))
    return out


def count_tokens(text, m):
    file, off = tokenizer_info()[m]; return max(1, len(_tokenizer(file).encode(text, add_special_tokens=False).ids) + off)


def short(m): return m.split("/")[-1]


def models(): return list(model()["models"])


def tasks_of(m):
    r = replay_table(); return sorted(r[r.model_id == m].task.unique())


# ---------------- prediction for a typed prompt ----------------
@lru_cache(None)
def by_type():
    """Per (LLM, request type), from the out-of-fold predictions: the 80% range of the log error, the real answer lengths (for
    'longer than x% of its answers') and the average/median factor (for time and energy). Chat answers and reasoning answers of the
    same LLM differ a lot, so when the request type is known these are more fitting than one set per LLM."""
    r = replay_table(); out = {}
    for (m, t), g in r.groupby(["model_id", "task"]):
        e = np.log1p(g.output_len) - np.log1p(g.pred_ml)
        out[(m, t)] = dict(lo=float(e.quantile(0.1)), hi=float(e.quantile(0.9)), dist=np.sort(g.output_len.values),
                           scale=float(g.output_len.sum() / g.pred_ml.sum()))
    return out


# Which request type's training data the prompt looks like, from the prompt text alone (data/type_clf.joblib, built by build_type.py;
# 99.7% right on unseen prompts, 99.3% of 16,827 outside LMArena chat prompts called chat; 验证.md §9.34). A prediction is "covered" only
# when the prompt looks like the chosen request type: e.g. a GPQA-style question sent as chat (thinking off) is in no training data, and
# the length model, which reads only the prompt, would predict the thinking-on length for it.
@lru_cache(None)
def type_classifier():
    f = DATA / "type_clf.joblib"
    return joblib.load(f)["clf"] if f.exists() else None


def looks_like(text):
    clf = type_classifier()
    if clf is None: return None   # not built: no check (every type counts as covered)
    p = clf.predict_proba([text])[0]
    return dict(type=str(clf.classes_[p.argmax()]), p={str(c): float(v) for c, v in zip(clf.classes_, p)})


def predict(text, llms, task=None):
    """task: the request type (chat / reasoning / code). It does not change the prediction (the model only reads the prompt); it
    picks the range, the percentile and the time/energy factor measured on that type, when this LLM has data for it."""
    t0 = time.perf_counter()
    M = model(); meta = M["meta"].loc[llms]
    z = pd.DataFrame(dict(model_id=llms, architecture=meta.architecture.values, precision=meta.precision.values,
                          total_params=meta.total_params.values, active_params=meta.active_params.values))
    z["input_len"] = [float(count_tokens(text, m)) for m in llms]   # the LLM's own tokenizer, as in the training data
    S = M["svd"].transform(M["vec"].transform([text] * len(llms)))
    X = np.column_stack([z.model_id.map({m: i for i, m in enumerate(M["models"])}), z.architecture.map({a: i for i, a in enumerate(M["archs"])}),
                         z.precision.map({p: i for i, p in enumerate(M["precs"])}), z.total_params, z.active_params, z.input_len, np.log1p(z.input_len), S])
    lp = M["gbm"].predict(X); q = M["q"].loc[llms]
    predict_ms = (time.perf_counter() - t0) * 1000   # the part a server would run per request (not the similar-prompt search below)
    rec = arena().get(prompt_key(text), {})   # real LMArena answers to this exact prompt, if it is one
    look = looks_like(text)
    rows = []
    for m, l, lo, hi, n_in in zip(llms, lp, q.lo.values, q.hi.values, z.input_len):
        seen = tasks_of(m); pred = float(np.expm1(l))
        bt = by_type().get((m, task)) if task else None
        if bt: lo, hi, dist, scale = bt["lo"], bt["hi"], bt["dist"], bt["scale"]
        else: dist, scale = M["dist"][m], M["scale"][m]
        pct = float(np.searchsorted(dist, pred) / len(dist))
        rows.append(dict(model=m, name=short(m), pred=pred, expected=pred * scale, lo=float(np.expm1(l + lo)), hi=float(np.expm1(l + hi)), input_tokens=float(n_in),
                         pct=pct, seen=seen, arena=rec.get(m, []), by_type=bool(bt),
                         covered=task is None or (bool(bt) and (look is None or look["type"] == task))))
    sim = (M["uniq_tfidf"] @ M["vec"].transform([text]).T).toarray().ravel(); top = np.argsort(-sim)[:5]
    similar = []
    for i in top:
        t = M["uniq_text"][i].replace("\n", " ")
        L = {short(m): (None if (m not in M["lengths"] or np.isnan(v := M["lengths"].loc[i, m])) else float(v)) for m in llms[:4]}
        similar.append(dict(text=t[:140] + ("…" if len(t) > 140 else ""), sim=float(sim[i]), lengths=L))
    return dict(rows=sorted(rows, key=lambda r: r["pred"]), similar=similar, similar_models=[short(m) for m in llms[:4]], predict_ms=predict_ms,
                looks_like=look)



@lru_cache(None)
def speed(n=300):
    """How long one prediction takes, as a server would run it: one incoming request, one LLM, on the CPU this service runs on.
    Timed on n real prompts from the dataset (random sample, fixed seed) for the default LLMs, after a warm-up of each (so the time
    does not include loading a tokenizer file, which happens once per LLM)."""
    M = model(); rng = np.random.default_rng(0)
    texts = [M["uniq_text"][i] for i in rng.choice(len(M["uniq_text"]), n, replace=False)]
    ok = [m for m in DEFAULT_MODELS if can_predict(m)]
    llms = [ok[i] for i in rng.integers(0, len(ok), n)]
    for m in ok: predict(texts[0], [m])
    ms = np.array([predict(t, [m])["predict_ms"] for t, m in zip(texts, llms)])
    return dict(n=n, median_ms=float(np.median(ms)), p99_ms=float(np.quantile(ms, 0.99)), max_ms=float(ms.max()),
                note="one request, one LLM, CPU only; counting tokens + TF-IDF + SVD + LightGBM, not counting the similar-prompt search")


# ---------------- replay set for the scheduler service ----------------
def replay(m):
    r = replay_table(); r = r[r.model_id == m]
    return dict(model=m, tasks=sorted(r.task.unique()),
                requests=r[["task", "output_len", "input_len", "pred_ml", "pred_lookup", "pred_mean"]].to_dict("list"))


# ---------------- Explore tables ----------------
@lru_cache(None)
def lengths():
    """Per-LLM answer-length quantiles for each request type."""
    req = replay_table(); out = {}
    for task in TASKS:
        d = req[req.task == task]
        q = d.groupby("model_id").output_len.quantile([.1, .25, .5, .75, .9]).unstack()
        q.columns = ["p10", "p25", "p50", "p75", "p90"]; q["n"] = d.groupby("model_id").size()
        q = q.sort_values("p50").reset_index(); q["name"] = q.model_id.map(short)
        out[task] = dict(rows=q.drop(columns="model_id").to_dict("records"), spread=float((q.p90 / q.p10).mean()))
    return out


def accuracy():
    A = pd.read_parquet(DATA / "accuracy.parquet"); B = pd.read_parquet(DATA / "accuracy_by_task.parquet")
    return dict(overall=A.to_dict("records"), by_task=B.to_dict("records"), splits=int(A.splits.iloc[0]), chosen="LightGBM (TF-IDF)",
                settings=model()["settings"])


@lru_cache(8)
def _long_labels(top):
    """Label = among the longest top% of answers for its LLM, cutoff from the other folds' requests."""
    r = replay_table(); q = 1 - top / 100
    cut = np.zeros(len(r))
    for f in r.fold.unique():
        thr = r[r.fold != f].groupby("model_id").output_len.quantile(q); i = (r.fold == f).values
        cut[i] = r.model_id[i].map(thr).values
    return r.output_len.values > cut, cut, r.fold.values


@lru_cache(16)
def _long_scores(top, method):
    """regression: log(predicted length / cutoff), > 0 means "long" at the plain cutoff.
    classifier: log-odds of the dedicated long/short classifier (build_long.py), > 0 means probability > 50%."""
    pos, cut, fold = _long_labels(top)
    if method == "classifier":
        p = np.clip(pd.read_parquet(DATA / "long_clf.parquet")[f"p{top}"].values, 1e-6, 1 - 1e-6)
        s = np.log(p / (1 - p))
    else:
        s = np.log1p(replay_table().pred_ml.values) - np.log1p(cut)
    return pos, s, fold


def has_classifier():
    return (DATA / "long_clf.parquet").exists()


def _confusion(pos, flag):
    tp, fn, fp, tn = (flag & pos).sum(), (~flag & pos).sum(), (flag & ~pos).sum(), (~flag & ~pos).sum()
    return dict(tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn), recall=tp / max(tp + fn, 1), false_alarm=fp / max(fp + tn, 1))


def _cost(pos, flag, ratio):
    return (ratio * (~flag & pos).sum() + (flag & ~pos).sum()) / len(pos)


def _honest_flags(pos, s, fold, ratio, cands):
    """Pick the cheapest threshold on the other folds, apply it to each fold (so the threshold never sees the requests it judges)."""
    flag = np.zeros(len(s), bool); base = np.zeros(len(s), bool); chosen = []
    for f in np.unique(fold):
        o, i = fold != f, fold == f
        t = cands[np.argmin([_cost(pos[o], s[o] > t_, ratio) for t_ in cands])]; chosen.append(t)
        flag[i] = s[i] > t
        base[i] = (ratio * pos[o].mean() > (1 - pos[o].mean()))   # no model: flag all or none, whichever is cheaper on the other folds
    return flag, base, float(np.median(chosen))


def long_requests(top=25, ratio=5.0, method="regression"):
    if method == "classifier" and not has_classifier(): method = "regression"
    pos, s, fold = _long_scores(int(top), method)
    cands = SHIFTS if method == "regression" else np.unique(np.quantile(s, np.linspace(0, 1, 201)))
    fpr, tpr, _ = roc_curve(pos, s); k = np.unique(np.linspace(0, len(fpr) - 1, 120).astype(int))
    flag, base, t = _honest_flags(pos, s, fold, ratio, cands)
    sweep = []
    for r in RATIOS:
        f, b, _ = _honest_flags(pos, s, fold, r, cands)
        sweep.append(dict(ratio=r, recall=_confusion(pos, f)["recall"], false_alarm=_confusion(pos, f)["false_alarm"],
                          cost=_cost(pos, f, r), cost_baseline=_cost(pos, b, r)))
    auc_all = {m: float(roc_auc_score(*_long_scores(int(top), m)[:2])) for m in (["regression", "classifier"] if has_classifier() else ["regression"])}
    return dict(top=top, ratio=ratio, method=method, share_long=float(pos.mean()), auc=auc_all[method], auc_by_method=auc_all,
                roc=dict(fpr=fpr[k].tolist(), tpr=tpr[k].tolist()), plain=_confusion(pos, s > 0),
                chosen=_confusion(pos, flag) | dict(cost=_cost(pos, flag, ratio), line=float(np.exp(t)) if method == "regression" else None),
                baseline=dict(cost=_cost(pos, base, ratio), flags_all=bool(base.mean() > 0.5)), sweep=sweep)
