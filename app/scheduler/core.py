# Scheduler service logic (owner: Wenxuan Yang): server measurements, the scheduling simulator and the recommendation.
# Owns data/configs.parquet (measured per-token time and energy of each server setup), data/matrix.parquet and data/curve.parquet
# (scheduling experiments), all built by build.py, and data/request_times.parquet (measured generation time of every request on
# each LLM's default setup, built by build_request_times.py) for the prompt page's time and energy estimates. The requests it replays, with their length estimates, come from the
# predictor service (GET /replay): those estimates are out-of-fold, so the simulation never uses a model that saw the prompt.
import os
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd, requests
from sim import simulate, arrivals, ALPHA

DATA = Path(__file__).parent / "data"
PREDICTOR_URL = os.environ.get("PREDICTOR_URL", "http://127.0.0.1:8001/api")
SEEDS = 3
GRACE_S = 1.0   # seconds of extra longest wait that always count as fair (see advise)
RULE_KEYS = ["short-first", "aging", "cap60", "cap120"]
PRED_KEYS = ["pred_ml", "pred_lookup", "output_len"]


class PredictorUnavailable(Exception):
    pass


@lru_cache(None)
def configs():
    return pd.read_parquet(DATA / "configs.parquet")


@lru_cache(64)
def replay(model):
    """Real requests of one LLM with out-of-fold length estimates, from the predictor service (cached)."""
    try:
        r = requests.get(PREDICTOR_URL + "/replay", params={"model": model}, timeout=60)
    except requests.ConnectionError:
        raise PredictorUnavailable(f"cannot reach the predictor service at {PREDICTOR_URL}")
    if not r.ok: raise PredictorUnavailable(f"predictor service answered {r.status_code}: {r.text[:200]}")
    return pd.DataFrame(r.json()["requests"])


def short(m): return m.split("/")[-1]


def models(): return sorted(configs().model_id.unique())


def model_tasks(model): return sorted(replay(model).task.unique())


VLLM_DEFAULT_SEQS = 1024   # vLLM's default max_num_seqs for its API server on H100 / H200 / B200 (v0.10.2 to current, vllm/engine/arg_utils.py)


def gpu_options(model):
    """GPU setups measured for this model, each with the request types measured on it (without running out of memory). Reasoning
    answers are long, so at high concurrency they fill the GPU memory and those setups were excluded: a setup only supports the
    types listed. Default for the scheduling advisor: what a server runs out of the box. vLLM allows up to 1,024 requests at once on
    these GPUs; the default is the setting closest to that on which ALL of the model's request types were measured, on the first GPU
    type and count in the list (no setup is filled in from another type's numbers)."""
    c = configs()[configs().model_id == model]
    g = c.groupby(["gpu_model", "num_gpus", "max_num_seqs"]).task.apply(lambda t: sorted(set(t))).reset_index()
    opts = [dict(gpu=a, n=int(n), b=int(b), tasks=t) for a, n, b, t in g.itertuples(index=False, name=None)]
    allt = sorted(set(c.task)); first = opts[0]
    same = [i for i, o in enumerate(opts) if o["gpu"] == first["gpu"] and o["n"] == first["n"] and o["tasks"] == allt]
    return opts, min(same, key=lambda i: abs(opts[i]["b"] - VLLM_DEFAULT_SEQS))


class NotMeasured(Exception):
    pass


def _step_s(model, gpu, n_gpus, B, w):
    """Time per generated token for this traffic mix: each request type's measured median on this exact setup, weighted by its share.
    Every type in the mix must have been measured on this setup; nothing is filled in from other types or setups."""
    cfg = configs()
    steps = cfg[(cfg.model_id == model) & (cfg.gpu_model == gpu) & (cfg.num_gpus == n_gpus) & (cfg.max_num_seqs == B)].set_index("task").median_itl_ms
    missing = [t for t in w if t not in steps.index]
    if missing: raise NotMeasured(f"request type(s) {missing} were not measured on {n_gpus}x {gpu} with {B} at once (they run out of GPU memory there)")
    return sum(w[t] * steps[t] for t in w) / sum(w.values()) / 1000


@lru_cache(None)
def hardware():
    """Default setup of every model (vLLM's default concurrency, or the closest measured for all its request types) with per-token time and energy for an answer of
    about 1,000 tokens (the 20 measured requests of closest length; an average over request types mixed chat with much slower
    reasoning runs)."""
    rows = []
    for m in models():
        e = estimate(m, 1000)
        rows.append(dict(model=m, name=short(m), gpu=e["gpu"], slots=e["slots"], ms_per_token=e["seconds"], j_per_token=e["wh"] * 3.6))
    return rows


KNN = 20


@lru_cache(None)
def request_times():
    T = pd.read_parquet(DATA / "request_times.parquet")
    return {m: (np.log(g.output_len.values.astype(float)), (g.gen_s / g.output_len).values, (g.energy_j / g.output_len).values, g.iloc[0])
            for m, g in T.groupby("model_id")}


def estimate(model, tokens):
    """Generation time and energy of an answer of `tokens` tokens on this LLM's default setup: the k requests of the closest answer
    length in the benchmark's per-request records (same LLM and setup), their mean time and energy per token, times `tokens`.
    Per-token time depends on what the server is busy with (reasoning runs slow down as the server fills with very long answers),
    so similar-length requests are a better reference than one average per setup (验证.md §9.22)."""
    lg, rt, re_, first = request_times()[model]
    nb = np.argsort(np.abs(lg - np.log(max(tokens, 1.0))))[:KNN]
    return dict(model=model, tokens=float(tokens), seconds=float(tokens * rt[nb].mean()), wh=float(tokens * re_[nb].mean() / 3600),
                gpu=f"{int(first.n)}x {first.gpu}", slots=int(first.b), k=int(len(nb)),
                neighbour_lengths=[int(np.exp(lg[nb]).min().round()), int(np.exp(lg[nb]).max().round())])


# ---------------- simulation ----------------
_POOL = None


def _pool():
    """Worker processes for the simulations: they are pure Python loops, so threads would not run them in parallel."""
    global _POOL
    if _POOL is None:
        from concurrent.futures import ProcessPoolExecutor
        # each worker process holds its own copy of numpy/pandas (~100 MB): on a small server (e.g. Streamlit Community Cloud, ~2 CPUs)
        # the front end sets SCHED_WORKERS=2, since more workers than CPUs only cost memory
        _POOL = ProcessPoolExecutor(max_workers=int(os.environ.get("SCHED_WORKERS") or min(8, os.cpu_count() or 2)))
    return _POOL


def _one(job):
    tag, args = job
    return tag, simulate(*args)


@lru_cache(256)
def capacity(model, gpu, n_gpus, B, mix):
    """How many requests per minute this setup can finish at most, for this traffic mix: B requests run at once, each holds its slot
    for its answer plus the prompt's reading cost (output + ALPHA x input tokens), one token step every step_s. This is the 100% of
    the load setting: at load x, requests arrive on average at x times this rate (same formula as sim.arrivals)."""
    pool = replay(model)
    w = {t: s for t, s in mix if s > 0}
    step_s = _step_s(model, gpu, n_gpus, B, w)
    work = sum(w[t] * (pool[pool.task == t].output_len + ALPHA * pool[pool.task == t].input_len).mean() for t in w) / sum(w.values())
    return dict(per_min=float(B / (work * step_s) * 60), mean_work_tokens=float(work), step_ms=float(step_s * 1000))


def _simulate(model, gpu, n_gpus, B, mix, load_level, n_requests=None):
    pool = replay(model)
    w = {t: s for t, s in mix if s > 0}
    step_s = _step_s(model, gpu, n_gpus, B, w)   # step time weighted by traffic mix (measured types only)
    # all at once: the batch size the user chose (the times grow with it); steady: enough requests for the queue to settle
    N = n_requests if (load_level == "burst" and n_requests) else max(2000, 8 * B); jobs = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        n_t = rng.multinomial(N, [w[t] / sum(w.values()) for t in w])
        s = pd.concat([pool[pool.task == t].sample(n, replace=True, random_state=seed) for t, n in zip(w, n_t)]).sample(frac=1, random_state=seed)
        L, I = s.output_len.values.astype(float), s.input_len.values.astype(float)
        arr = arrivals(L + ALPHA * I, B, load_level, rng)
        jobs.append((("none", "FCFS", seed), (L, I, arr, B, "FCFS", L, step_s)))
        for col in PRED_KEYS:
            for r in RULE_KEYS:
                rule, cap = ("cap", int(r[3:])) if r.startswith("cap") else (r, None)
                jobs.append(((col, r, seed), (L, I, arr, B, rule, s[col].values, step_s, cap)))
    # 13 options x 3 runs, all independent: run them in parallel (same results as running them one by one)
    rows = pd.DataFrame([dict(predictor=c, rule=r, seed=sd, **m) for (c, r, sd), m in _pool().map(_one, jobs)])
    # run-to-run error of "x% faster": per run, each option against arrival order on the same requests; standard error of the mean
    f = rows[rows.rule == "FCFS"].set_index("seed").mean_lat
    rows["faster_run"] = 1 - rows.mean_lat / rows.seed.map(f)
    res = rows.groupby(["predictor", "rule"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    res["faster_se"] = rows.groupby(["predictor", "rule"]).faster_run.std().values / np.sqrt(SEEDS)
    return res, step_s, N


def advise(model, gpu, n_gpus, B, mix, load_level, tol, n_requests=None):
    """Simulate every estimate x rule, then pick the fastest usable option (FCFS or our ML) within the fairness limit."""
    res, step_s, N = _simulate(model, gpu, n_gpus, B, tuple(mix), load_level, n_requests); res = res.copy()
    cap = capacity(model, gpu, n_gpus, B, tuple(mix))
    fcfs = res[res.rule == "FCFS"].iloc[0]
    res["faster"] = 1 - res.mean_lat / fcfs.mean_lat; res["wait_rel"] = res.max_wait / fcfs.max_wait
    # fair = the longest wait grows at most to tol x today's, or by at most GRACE_S: with almost no queue (today's longest wait ~0.2 s)
    # a ratio means nothing, and nobody notices a wait a fraction of a second longer
    res["ok"] = (res.wait_rel <= tol + 1e-9) | (res.max_wait <= fcfs.max_wait + GRACE_S)
    cand = res[((res.rule == "FCFS") | (res.predictor == "pred_ml")) & res.ok]
    best = cand.loc[cand.mean_lat.idxmin()]
    keep = bool(best.rule == "FCFS" or best.faster < 0.02)
    fcfs = res[res.rule == "FCFS"].iloc[0]   # re-read so it carries faster / wait_rel / ok like every other option
    if keep: best = fcfs
    res["recommended"] = (~keep) & (res.predictor == best.predictor) & (res.rule == best.rule)
    rec = lambda r: {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}
    return dict(options=[rec(r) for r in res.to_dict("records")], fcfs=rec(fcfs.to_dict()), best=rec(best.to_dict()), keep=keep,
                step_ms=step_s * 1000, n=N, seeds=SEEDS, B=B, single_task=len(mix) == 1, capacity_per_min=cap["per_min"],
                arrivals_per_min=None if load_level == "burst" else cap["per_min"] * load_level,
                finish_all_min=N / cap["per_min"] if load_level == "burst" else None)


# ---------------- Explore tables ----------------
def matrix():
    return pd.read_parquet(DATA / "matrix.parquet").to_dict("records")


def curve():
    c = pd.read_parquet(DATA / "curve.parquet")
    return c.astype(object).where(c.notna(), None).to_dict("records")
