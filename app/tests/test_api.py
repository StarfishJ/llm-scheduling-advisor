# API tests for both backend services (run with the services up, from the project root):
#   .venv/bin/python -I app/tests/test_api.py
# Checks every endpoint, every LLM, edge-case inputs, and that invalid inputs are rejected with 400/404.
import math, os, sys, time, requests

PRED = os.environ.get("PREDICTOR_URL", "http://127.0.0.1:8001/api")
SCHED = os.environ.get("SCHEDULER_URL", "http://127.0.0.1:8002/api")
FAIL, N = [], 0


def check(cond, what):
    global N
    N += 1
    if not cond: FAIL.append(what); print("  FAIL:", what, flush=True)


def finite(*xs): return all(isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


T0 = time.time()
# ---------------- predictor ----------------
print("predictor", flush=True)
check(requests.get(PRED + "/health").ok, "predictor /health")
info = requests.get(PRED + "/models").json(); models = [m["id"] for m in info["models"]]
check(len(models) == 27, f"27 models, got {len(models)}")
check(all(m in models for m in info["default_models"]), "default models exist")
check(all(m["typed"] for m in info["models"]), "every LLM has its tokenizer (typed prompts accepted)")
r = requests.post(PRED + "/predict", json={"text": "请详细解释一下量子计算的基本原理。", "models": ["Qwen/Qwen3-32B", "meta-llama/Llama-3.1-8B-Instruct"]}).json()
tok = {x["name"]: x["input_tokens"] for x in r["rows"]}
check(tok["Qwen3-32B"] == 9 and tok["Llama-3.1-8B-Instruct"] == 15, f"Chinese prompt counted with each LLM's tokenizer: {tok}")
TEXTS = {"short": "Hi", "normal": "Explain how vaccines work.", "chinese": "请详细解释一下量子计算的基本原理。",
         "long": "Summarize the following text. " + "The quick brown fox jumps over the lazy dog. " * 500,
         "code": "def fib(n):\n    if n < 2:\n        return n\n    return fib(n-1) + fib(n-2)\n\n# complete the memoized version\ndef fib_memo(n, cache={}):"}
for i in range(0, 27, 6):   # every model, in groups of up to 6 (the API limit)
    group = models[i:i + 6]
    for name, text in TEXTS.items():
        r = requests.post(PRED + "/predict", json={"text": text, "models": group})
        check(r.ok, f"/predict {name} {group[0]}…: {r.status_code}")
        if not r.ok: continue
        d = r.json(); check(len(d["rows"]) == len(group), f"/predict {name}: one row per model")
        for row in d["rows"]:
            ok = finite(row["pred"], row["lo"], row["hi"], row["expected"], row["input_tokens"], row["pct"])
            check(ok and 0 < row["lo"] <= row["pred"] <= row["hi"] and row["expected"] >= row["pred"] * 0.5 and 0 <= row["pct"] <= 1
                  and row["input_tokens"] >= 1, f"/predict {name} {row['name']}: values {row}")
        check(len(d["similar"]) == 5 and all(0 <= s["sim"] <= 1.0001 for s in d["similar"]), f"/predict {name}: similar prompts")
        check(finite(d["predict_ms"]) and 0 < d["predict_ms"] < 2000, f"/predict {name}: timing {d.get('predict_ms')}")
for m in models:
    r = requests.get(PRED + "/replay", params={"model": m}).json()
    n = len(r["requests"]["output_len"]); check(n > 100 and all(len(v) == n for v in r["requests"].values()), f"/replay {m}: {n} rows")
    check(all(x > 0 for x in r["requests"]["pred_ml"]), f"/replay {m}: positive estimates")
ar = requests.post(PRED + "/predict", json={"text": "  What might methane-based life look like, and how might abiogenesis work at the temperature ranges needed for liquid methane?\n", "models": ["google/gemma-3-27b-it", "meta-llama/Llama-3.1-8B-Instruct"]}).json()
ar = {x["name"]: x["arena"] for x in ar["rows"]}
check(ar == {"gemma-3-27b-it": [1742], "Llama-3.1-8B-Instruct": []}, f"/predict: recorded LMArena answer found despite extra spaces ({ar})")
check(requests.post(PRED + "/predict", json={"text": "Explain how vaccines work.", "models": ["google/gemma-3-27b-it"]}).json()["rows"][0]["arena"] == [], "/predict: no LMArena answer for other prompts")
tt = {t: requests.post(PRED + "/predict", json={"text": "Explain recursion.", "models": ["Qwen/Qwen3-32B"], **({"task": t} if t else {})}).json()["rows"][0]
      for t in (None, "lm-arena-chat", "gpqa")}
check(len({round(r["pred"], 6) for r in tt.values()}) == 1 and tt["gpqa"]["by_type"] and not tt[None]["by_type"] and tt["gpqa"]["pct"] < tt["lm-arena-chat"]["pct"],
      "/predict: the request type does not change the prediction, only the range / percentile used")
check(requests.post(PRED + "/predict", json={"text": "hi", "models": models[:1], "task": "other"}).status_code == 400, "predictor rejects an unknown task")
# live check: always answers (providers that are not set up are listed with ready = false); a run needs a working provider
lv = requests.get(PRED + "/live-models").json(); pv = {p["id"]: p for p in lv["providers"]}
check(set(pv) == {"ollama", "google", "openai", "anthropic", "compat"}, "/live-models lists the 5 providers")
check(all(m["data_model"] is None for k in ("openai", "anthropic") for m in pv[k]["models"]), "GPT / Claude models have no data model")
check(requests.post(PRED + "/run-live", json={"text": "hi", "provider": "nope", "model": "x"}).status_code == 400, "/run-live rejects an unknown provider")
check(requests.post(PRED + "/run-live", json={"text": " ", "provider": "ollama", "model": "x"}).status_code == 400, "/run-live rejects an empty prompt")
for k in ("openai", "anthropic", "compat"):
    if not pv[k]["ready"]:
        check(requests.post(PRED + "/run-live", json={"text": "hi", "provider": k, "model": "x"}).status_code == 400, f"/run-live: {k} not set up -> 400")
olm = [m for m in pv["ollama"]["models"] if m["data_model"]]
if os.environ.get("LIVE_RUN") and olm:   # sends one real request (slow): LIVE_RUN=1
    r = requests.post(PRED + "/run-live", json={"text": "Name three prime numbers.", "provider": "ollama", "model": olm[0]["id"], "seed": 1}).json()
    check(r["comparable"] and r["real"] > 0 and finite(r["pred"], r["ratio"]) and r["lo"] <= r["pred"] <= r["hi"], f"/run-live ollama: {r.get('real')}")
sp = requests.get(PRED + "/speed").json()
check(sp["n"] == 300 and 0 < sp["median_ms"] <= sp["p99_ms"] <= sp["max_ms"] < 1000, f"/speed sane: {sp}")
L = requests.get(PRED + "/lengths").json(); check(set(L) == {"lm-arena-chat", "gpqa", "sourcegraph-fim"}, "/lengths tasks")
A = requests.get(PRED + "/accuracy").json(); check(len(A["overall"]) == 11 and A["splits"] == 10, "/accuracy 11 models x 10 splits")
lgb = next(x for x in A["overall"] if x["model"] == "LightGBM (TF-IDF)"); check(abs(lgb["log_mae"] - 0.754) < 0.001, "/accuracy LightGBM 0.754")
for top in (10, 25, 50):
    for ratio in (0.5, 1, 5, 20):
        for method in ("regression", "classifier"):
            r = requests.get(PRED + "/long-requests", params={"top": top, "ratio": ratio, "method": method})
            check(r.ok, f"/long-requests {top} {ratio} {method}: {r.status_code}")
            if not r.ok: continue
            d = r.json(); c = d["chosen"]
            check(c["tp"] + c["fn"] + c["fp"] + c["tn"] == 23880 and 0 <= c["recall"] <= 1 and 0.5 < d["auc"] < 1 and len(d["sweep"]) == 9,
                  f"/long-requests {top} {ratio} {method}: consistent")
            check(c["cost"] <= d["baseline"]["cost"] + 0.02, f"/long-requests {top} {ratio} {method}: not worse than no model ({c['cost']:.3f} vs {d['baseline']['cost']:.3f})")
# invalid inputs must be rejected
# which request type a prompt looks like (build_type.py): a GPQA-style question is reasoning in any request type, so as chat it is not covered
GPQA_Q = ("What is the correct answer to the following question: Which gas makes up most of Earth's atmosphere?\n\nChoices:\n"
          "(A) Oxygen\n(B) Nitrogen\n(C) Argon\n(D) Carbon dioxide")
for text, task, want_type, want_cov in [(GPQA_Q, "gpqa", "gpqa", True), (GPQA_Q, "lm-arena-chat", "gpqa", False),
                                        ("please tell me a joke", "lm-arena-chat", "lm-arena-chat", True), ("please tell me a joke", "gpqa", "lm-arena-chat", False)]:
    r = requests.post(PRED + "/predict", json={"text": text, "models": ["Qwen/Qwen3-32B"], "task": task}).json()
    check(r["looks_like"]["type"] == want_type and r["rows"][0]["covered"] == want_cov,
          f"/predict looks_like {text[:20]!r} as {task}: {r['looks_like']['type']}, covered {r['rows'][0]['covered']}")
lvp = {p["id"]: p for p in requests.get(PRED + "/live-models").json()["providers"]}
check("google" in lvp and (lvp["google"]["ready"] or "GEMINI_API_KEY" in lvp["google"]["setup"]), "/live-models lists Google AI Studio (ready, or says how to set it up)")
check(all(m["data_model"] in ("google/gemma-3-27b-it", "google/gemma-3-12b-it") for m in lvp["google"]["models"]), "/live-models: Google offers only the Gemma models in our data")
bad = [("POST", "/run-live", {"text": "hi", "provider": "ollama", "model": "llama3.1:8b", "runs": 2}, 400), ("POST", "/predict", {"text": "   ", "models": models[:1]}, 400), ("POST", "/predict", {"text": "hi", "models": models[:7]}, 400),
       ("POST", "/predict", {"text": "hi", "models": ["nope/nope"]}, 400), ("POST", "/predict", {"text": "", "models": models[:1]}, 400),
       ("POST", "/predict", {"text": "hi", "models": []}, 400), ("GET", "/replay", {"model": "nope"}, 404),
       ("GET", "/long-requests", {"top": 30}, 400), ("GET", "/long-requests", {"ratio": 100}, 400), ("GET", "/long-requests", {"method": "x"}, 400)]
for meth, path, payload, want in bad:
    r = requests.request(meth, PRED + path, **({"json": payload} if meth == "POST" else {"params": payload}))
    check(r.status_code == want, f"predictor rejects {path} {payload}: got {r.status_code}, want {want}")
print(f"  done in {time.time() - T0:.0f}s", flush=True)

# ---------------- scheduler ----------------
print("scheduler", flush=True)
check(requests.get(SCHED + "/health").ok, "scheduler /health")
sm = [m["id"] for m in requests.get(SCHED + "/models").json()["models"]]
check(sorted(sm) == sorted(models), "scheduler and predictor list the same LLMs")
H = requests.get(SCHED + "/hardware").json(); check(len(H) == 27 and all(h["ms_per_token"] > 0 and h["j_per_token"] > 0 for h in H), "/hardware 27 positive rows")
E = requests.post(SCHED + "/estimate", json={"items": [dict(model=m, tokens=t) for m in models for t in (50, 600, 6000)][:30]})
check(E.ok, f"/estimate: {E.status_code}")
for m in models:   # every LLM: positive, and a longer answer takes longer
    e = requests.post(SCHED + "/estimate", json={"items": [dict(model=m, tokens=t) for t in (50, 600, 6000)]}).json()
    check(all(x["seconds"] > 0 and x["wh"] > 0 and x["k"] == 20 for x in e) and e[0]["seconds"] < e[1]["seconds"] < e[2]["seconds"], f"/estimate {m}: {e}")
q = requests.post(SCHED + "/estimate", json={"items": [dict(model="Qwen/Qwen3-14B", tokens=600), dict(model="Qwen/Qwen3-14B", tokens=6000)]}).json()
check(q[1]["seconds"] / 6000 > 1.5 * q[0]["seconds"] / 600, f"/estimate: long answers use the slower measured per-token time ({q})")
for body in [{"items": [dict(model="nope", tokens=100)]}, {"items": [dict(model=models[0], tokens=0)]}, {"items": []}]:
    check(requests.post(SCHED + "/estimate", json=body).status_code == 400, f"scheduler rejects /estimate {body}")
c16 = requests.post(SCHED + "/capacity", json=dict(model="Qwen/Qwen3-32B", gpu="B200", n_gpus=1, slots=16, mix=[dict(task="lm-arena-chat", share=100)])).json()
c64 = requests.post(SCHED + "/capacity", json=dict(model="Qwen/Qwen3-32B", gpu="B200", n_gpus=1, slots=64, mix=[dict(task="lm-arena-chat", share=100)])).json()
cg = requests.post(SCHED + "/capacity", json=dict(model="Qwen/Qwen3-32B", gpu="B200", n_gpus=1, slots=16, mix=[dict(task="gpqa", share=100)])).json()
check(c16["per_min"] > 0 and c64["per_min"] > c16["per_min"] and cg["per_min"] < c16["per_min"], f"/capacity: more slots finish more, long reasoning answers fewer ({c16}, {c64}, {cg})")
check(requests.post(SCHED + "/capacity", json=dict(model="nope", gpu="B200", n_gpus=1, slots=16, mix=[dict(task="gpqa", share=100)])).status_code == 400, "/capacity rejects unknown model")
check(len(requests.get(SCHED + "/matrix").json()) == 24 * 16, "/matrix 24 scenarios x 16")
check(len(requests.get(SCHED + "/curve").json()) == 13, "/curve 13 points")


def sim(**kw):
    return requests.post(SCHED + "/simulate", json=kw, timeout=300)


q32 = requests.get(SCHED + "/setup", params={"model": "Qwen/Qwen3-32B"}).json()["gpus"][0]
bb = dict(model="Qwen/Qwen3-32B", gpu=q32["gpu"], n_gpus=q32["n"], slots=q32["b"], mix=[dict(task="lm-arena-chat", share=100)], arrivals="burst")
s1, s2 = sim(**bb, batch=200).json(), sim(**bb, batch=1000).json()
check(s1["n"] == 200 and s2["n"] == 1000 and s2["fcfs"]["mean_lat"] > 3 * s1["fcfs"]["mean_lat"] and s2["finish_all_min"] > 4 * s1["finish_all_min"],
      f"/simulate all at once: the batch size sets the scale ({s1['fcfs']['mean_lat']:.0f} s vs {s2['fcfs']['mean_lat']:.0f} s)")
check(sim(**bb, batch=20).status_code == 400, "scheduler rejects a batch below 50")


def check_advice(r, what, tol):
    check(r.ok, f"{what}: {r.status_code} {r.text[:150] if not r.ok else ''}")
    if not r.ok: return
    d = r.json(); o = d["options"]
    check(len(o) == 13 and all(finite(x["mean_lat"], x["max_wait"], x["faster"]) for x in o), f"{what}: 13 finite options")
    b = d["best"]; check(d["keep"] or (b["predictor"] == "pred_ml" and (b["wait_rel"] <= tol + 1e-9 or b["max_wait"] <= d["fcfs"]["max_wait"] + 1.0) and b["faster"] >= 0.02), f"{what}: recommendation obeys the rules")
    check(sum(x["recommended"] for x in o) == (0 if d["keep"] else 1), f"{what}: exactly one recommended row")


for m in sm:
    s = requests.get(SCHED + "/setup", params={"model": m}).json(); g = s["gpus"][s["default"]]; tasks = s["tasks"]
    check(len(s["gpus"]) > 0 and 1 <= len(tasks) <= 2, f"/setup {m}")
    base = dict(model=m, gpu=g["gpu"], n_gpus=g["n"], slots=g["b"])
    for t in tasks: check_advice(sim(**base, mix=[dict(task=t, share=100)], load_pct=95, tol=1.5), f"simulate {m} {t} 100%", 1.5)
    if len(tasks) == 2:
        check_advice(sim(**base, mix=[dict(task=tasks[0], share=50), dict(task=tasks[1], share=50)], arrivals="burst", tol=1.5), f"simulate {m} 50/50 burst", 1.5)
        check_advice(sim(**base, mix=[dict(task=tasks[0], share=0), dict(task=tasks[1], share=100)], load_pct=50, tol=3.0), f"simulate {m} 0/100 load 50 tol 3", 3.0)
    else:
        check_advice(sim(**base, mix=[dict(task=tasks[0], share=100)], load_pct=99, tol=1.0), f"simulate {m} load 99 tol 1", 1.0)
print(f"  every model simulated, {time.time() - T0:.0f}s", flush=True)
for m in ["openai/gpt-oss-20b", "Qwen/Qwen3-32B", "meta-llama/Llama-3.1-405B-Instruct"]:   # smallest and largest batch size
    s = requests.get(SCHED + "/setup", params={"model": m}).json()
    ok_g = [x for x in s["gpus"] if s["tasks"][0] in x["tasks"]]   # only setups on which this request type was measured
    for g in (min(ok_g, key=lambda x: x["b"]), max(ok_g, key=lambda x: x["b"])):
        check_advice(sim(model=m, gpu=g["gpu"], n_gpus=g["n"], slots=g["b"], mix=[dict(task=s["tasks"][0], share=100)], load_pct=90, tol=2.0),
                     f"simulate {m} {g['b']} at once", 2.0)
q = requests.get(SCHED + "/setup", params={"model": "Qwen/Qwen3-32B"}).json()["gpus"][0]
okb = dict(model="Qwen/Qwen3-32B", gpu=q["gpu"], n_gpus=q["n"], slots=q["b"])
bad = [dict(okb, mix=[dict(task="gpqa", share=0)]), dict(okb, mix=[dict(task="sourcegraph-fim", share=100)]), dict(okb, slots=12345, mix=[dict(task="gpqa", share=100)]),
       dict(okb, model="nope", mix=[dict(task="gpqa", share=100)]), dict(okb, mix=[dict(task="gpqa", share=100)], load_pct=100),
       dict(okb, mix=[dict(task="other", share=100)]), dict(okb, mix=[dict(task="gpqa", share=100)], tol=5)]
for b in bad:
    r = sim(**b); check(r.status_code == 400, f"scheduler rejects {b}: got {r.status_code}")
# a request type the model has no data for is refused even next to one it has (it used to be dropped silently)
llama = dict(model="meta-llama/Llama-3.1-8B-Instruct", gpu="B200", n_gpus=1, slots=128)
for path, extra in [("/simulate", dict(arrivals="burst", batch=1024)), ("/capacity", {})]:
    for body in [dict(okb, mix=[dict(task="lm-arena-chat", share=50), dict(task="sourcegraph-fim", share=50)]),
                 dict(llama, mix=[dict(task="gpqa", share=50), dict(task="lm-arena-chat", share=50)])]:
        r = requests.post(SCHED + path, json=dict(body, **extra), timeout=300)
        check(r.status_code == 400 and "has no data for request type" in r.text, f"{path} refuses an untrained type in {body['model']} {body['mix']}: {r.status_code}")
check(requests.get(SCHED + "/setup", params={"model": "nope"}).status_code == 404, "scheduler /setup unknown model -> 404")
q512 = requests.post(SCHED + "/simulate", json=dict(model="Qwen/Qwen3-32B", gpu="B200", n_gpus=1, slots=512, mix=[dict(task="gpqa", share=30), dict(task="lm-arena-chat", share=70)]))
check(q512.status_code == 400 and "not measured" in q512.text, "scheduler rejects a traffic mix with a request type not measured on that setup")

print(f"\n{N - len(FAIL)}/{N} checks passed in {time.time() - T0:.0f}s")
sys.exit(1 if FAIL else 0)
