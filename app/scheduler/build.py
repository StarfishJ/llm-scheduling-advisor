# Build everything the scheduler service serves (offline, run from the project root, with the predictor service running):
#   .venv/bin/python app/predictor/server.py &      # the requests and length estimates come from it
#   .venv/bin/python app/scheduler/build.py
# Owner: Wenxuan Yang.
# 1. configs.parquet: measured per-token time and energy of every server setup that is NOT memory-bound (same rule as
#    proposal_checks/idea1_memory_bound_check.py), per request type.
# 2. matrix.parquet: the scheduling experiment of proposal_checks/idea1_matrix.py, rerun with the final model's out-of-fold
#    estimates: 3 LLMs x {16, 64} requests at once x {80, 90, 97% load, all at once} x 4 length estimates x 4 rules, 5 runs of
#    3,000 requests each, every result relative to FCFS on the same requests and arrivals.
# 3. curve.parquet: how much ranking quality matters - the true length with noise of different sizes, plus the real estimates,
#    on one busy scenario (Qwen3-32B, 16 at once, 97% load, shortest first), 8 runs.
import itertools, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, requests
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from sim import simulate, arrivals, ALPHA

ROOT = HERE.parents[1]; OUT = HERE / "data"; OUT.mkdir(exist_ok=True)
PREDICTOR_URL = os.environ.get("PREDICTOR_URL", "http://127.0.0.1:8001/api")
MODELS = ["Qwen/Qwen3-32B", "deepseek-ai/DeepSeek-V3.1", "nvidia/NVIDIA-Nemotron-Nano-9B-v2"]
PREDS = ["pred_mean", "pred_lookup", "pred_ml", "output_len"]
RULES = ["short-first", "aging", "cap60", "cap120"]
LOADS = [0.8, 0.9, 0.97, "burst"]


def build_configs():
    mb = pd.read_csv(ROOT / "data/ml_energy_benchmark_v3/derived/mem_bound_text.csv")
    ok = mb[~((mb.util < 0.8) & (mb.kv_usage > 0.9)) & mb.is_stable.astype(bool)]
    cfg = ok.groupby(["model_id", "gpu_model", "num_gpus", "max_num_seqs", "task"])[["median_itl_ms", "energy_per_token_joules"]].median().reset_index()
    cfg.to_parquet(OUT / "configs.parquet", index=False)
    print(f"configs: {cfg.groupby(['model_id', 'gpu_model', 'num_gpus', 'max_num_seqs']).ngroups} setups of {cfg.model_id.nunique()} LLMs", flush=True)
    return cfg


def replay(m):
    r = requests.get(PREDICTOR_URL + "/replay", params={"model": m}, timeout=60); r.raise_for_status()
    return pd.DataFrame(r.json()["requests"])


def step_s(cfg, m, B, pool):
    """Per-token time on the model's B200 setup with exactly B requests at once: each request type's measured median, weighted by
    that type's share of the replayed requests. Every type must have been measured there (no nearest setting, no filling in)."""
    c = cfg[(cfg.model_id == m) & (cfg.gpu_model == "B200")]
    c = c[(c.num_gpus == c.num_gpus.min()) & (c.max_num_seqs == B)].set_index("task").median_itl_ms
    share = pool.task.value_counts(normalize=True)
    missing = [t for t in share.index if t not in c.index]
    assert not missing, f"{m}: {missing} not measured with {B} at once"
    return float(sum(share[t] * c[t] for t in share.index)) / 1000


def scenario(job):
    m, B, load, seed, pool, st = job
    rng = np.random.default_rng(seed); s = pool.sample(3000, replace=True, random_state=seed).reset_index(drop=True)
    L, I = s.output_len.values.astype(float), s.input_len.values.astype(float); arr = arrivals(L + ALPHA * I, B, load, rng)
    f = simulate(L, I, arr, B, "FCFS", L, st); out = []
    for p, r in itertools.product(PREDS, RULES):
        rule, cap = ("cap", int(r[3:])) if r.startswith("cap") else (r, None)
        x = simulate(L, I, arr, B, rule, s[p].values, st, cap)
        out.append(dict(model=m.split("/")[1], slots=B, load=str(load), seed=seed, predictor=p, rule=r, lat_r=x["mean_lat"] / f["mean_lat"],
                        wait_r=x["max_wait"] / f["max_wait"], fcfs_lat=f["mean_lat"]))
    return out


def curve_run(job):
    seed, pool, st = job
    rng = np.random.default_rng(seed); s = pool.sample(3000, replace=True, random_state=seed).reset_index(drop=True)
    L, I = s.output_len.values.astype(float), s.input_len.values.astype(float); arr = arrivals(L + ALPHA * I, 16, 0.97, rng)
    fcfs = simulate(L, I, arr, 16, "FCFS", L, st)["mean_lat"]
    cand = [("noise", sg, np.expm1(np.log1p(L) + rng.normal(0, sg, len(L)))) for sg in [6, 3, 2, 1.5, 1.2, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0]]
    cand += [("pred_lookup", None, s.pred_lookup.values), ("pred_ml", None, s.pred_ml.values)]
    return [dict(kind=k, sigma=sg, seed=seed, rank_corr=spearmanr(p, L)[0], lat_r=simulate(L, I, arr, 16, "short-first", p, st)["mean_lat"] / fcfs)
            for k, sg, p in cand]


if __name__ == "__main__":
    cfg = build_configs()   # 1. server measurements (inside the guard: worker processes re-import this file)
    pools = {m: replay(m) for m in MODELS}
    with ProcessPoolExecutor(min(8, os.cpu_count() or 2)) as ex:
        # ---- 2. scheduling matrix
        jobs = [(m, B, ld, sd, pools[m], step_s(cfg, m, B, pools[m])) for m, B, ld, sd in itertools.product(MODELS, [16, 64], LOADS, range(5))]
        R = pd.DataFrame([row for rows in ex.map(scenario, jobs) for row in rows])
        mat = R.groupby(["model", "slots", "load", "predictor", "rule"]).agg(lat_r=("lat_r", "mean"), lat_sd=("lat_r", "std"), wait_r=("wait_r", "mean"),
                                                                           fcfs_lat=("fcfs_lat", "mean")).reset_index()
        mat["saved"] = 1 - mat.lat_r
        orc = mat[(mat.predictor == "output_len") & (mat.rule == "short-first")].set_index(["model", "slots", "load"]).lat_r
        mat["busy"] = [orc[k] <= 0.95 for k in zip(mat.model, mat.slots, mat.load)]   # the true length saves >= 5%: ordering can matter
        mat.to_parquet(OUT / "matrix.parquet", index=False)
        sf = mat[mat.busy & (mat.rule == "short-first")].groupby("predictor").lat_r.mean()
        print(f"matrix: {int(orc.le(0.95).sum())} busy scenarios of {len(orc)}; shortest-first latency vs FCFS on busy ones:\n{sf.round(3)}", flush=True)
        # ---- 3. accuracy vs scheduling curve
        st = step_s(cfg, "Qwen/Qwen3-32B", 16, pools["Qwen/Qwen3-32B"])
        C = pd.DataFrame([row for rows in ex.map(curve_run, [(sd, pools["Qwen/Qwen3-32B"], st) for sd in range(8)]) for row in rows])
        cur = C.groupby(["kind", "sigma"], dropna=False)[["rank_corr", "lat_r"]].mean().reset_index()
        cur.to_parquet(OUT / "curve.parquet", index=False); print(cur.round(3).to_string())
