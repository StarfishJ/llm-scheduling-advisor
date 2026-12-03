# Measured generation time and energy of every request on each LLM's default server setup (core.gpu_options: vLLM's default of
# 1,024 requests at once on H100/B200, or the closest setting measured for all the LLM's request types), for the prompt page's
# time and energy estimates. Owner: Wenxuan Yang.
#   .venv/bin/python -I app/scheduler/build_request_times.py
# Input: the benchmark's per-request records of those runs (data/default_runs.csv lists them, ~1.4 GB, downloaded from
# huggingface.co/datasets/ml-energy/benchmark-v3 into data/ml_energy_benchmark_v3/ with the same paths).
# Output: data/request_times.parquet, one row per request: LLM, request type, answer length, generation time (sum of the gaps
# between its tokens, so queueing is excluded) and the energy the benchmark attributed to it. The benchmark does not meter each
# request: it splits the run's GPU energy evenly per output token, so the energy estimate is the per-token energy of the runs whose
# answers were of similar length (its leave-one-out check below is therefore trivially exact within one run).
# Why per request: the per-token time is a property of the run (what the server was busy with), not of one request. Reasoning
# runs slow down to 3-6x the chat speed as the server fills with very long answers (proposal_checks/time_knn_check.py,
# 验证.md §9.22), so an average over request types was 2x off. The app estimates from the k requests of similar length instead.
import json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; BENCH = ROOT / "data/ml_energy_benchmark_v3"
K = 20

if __name__ == "__main__":
    runs = pd.read_csv(HERE / "data/default_runs.csv")
    rows = []
    for r in runs.itertuples():
        f = BENCH / r.path
        if not f.exists(): raise SystemExit(f"missing {f}: download the runs listed in data/default_runs.csv first")
        for x in json.load(open(f))["results"]:
            if str(x.get("success")) != "True" or not x["itl"] or int(x["output_len"]) < 1: continue
            rows.append(dict(model_id=r.model, task=r.task, gpu=r.gpu, n=int(r.n), b=int(r.b), output_len=int(x["output_len"]),
                             gen_s=float(np.sum(x["itl"])), energy_j=float(x["energy"])))
    T = pd.DataFrame(rows); T.to_parquet(HERE / "data/request_times.parquet", index=False)
    print(f"{len(T)} requests, {T.model_id.nunique()} LLMs -> data/request_times.parquet")
    # leave-one-out check with the true length: k nearest by answer length (log scale), mean time and energy per token x length
    errs = {"time": [], "energy": []}
    for m, g in T.groupby("model_id"):
        L = g.output_len.values.astype(float); D = np.abs(np.log(L)[:, None] - np.log(L)[None, :]); np.fill_diagonal(D, np.inf)
        nb = np.argsort(D, axis=1)[:, :K]
        for k, col in [("time", "gen_s"), ("energy", "energy_j")]:
            v = g[col].values; est = L * (v / L)[nb].mean(1); errs[k] += list(np.abs(np.log(est / v)))
    for k, e in errs.items():
        e = np.array(e); print(f"{k}: median {np.exp(np.median(e)):.3f}x off, within 2x {np.mean(e < np.log(2)):.1%} (true length, k = {K}, leave-one-out)")
