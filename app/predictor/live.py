# Live check (owner: Yuchen Huang): send a typed prompt to a real LLM, count the tokens it really generates, and compare with
# our prediction. The prediction is made first, from the prompt only, as a server would before generation.
#
# Providers (each is offered only when it is set up on the machine running this service; keys never leave this service):
#   ollama     local LLMs in Ollama (OLLAMA_URL, default http://localhost:11434). Free; same settings as the external validation.
#   openai     the OpenAI API (ChatGPT models)            needs OPENAI_API_KEY
#   anthropic  the Claude API                             needs ANTHROPIC_API_KEY
#   google     Google AI Studio: Gemma 3 27B / 12B, free  needs GEMINI_API_KEY (aistudio.google.com)
#   compat     any OpenAI-compatible API (OpenRouter, Together, a vLLM server, ...)   needs OPENAI_COMPAT_BASE_URL (+ OPENAI_COMPAT_API_KEY)
#              These serve the same open LLMs as our data (Qwen3, Llama 3.1, gpt-oss, DeepSeek, ...), so they can be compared.
#
# Only an LLM in our data (the 27 of ML.ENERGY) has a prediction to compare with. Any other LLM (GPT, Claude, ...) still runs and
# shows its real length, but the result says there is no training data for it.
import os, re, time
import numpy as np, requests
import core

OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")
GOOGLE = os.environ.get("GOOGLE_API_BASE", "https://generativelanguage.googleapis.com/v1beta")   # Google AI Studio (Gemini API)
GOOGLE_KEY = lambda: os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
# Google AI Studio model -> LLM in our data (free tier; Gemma has chat data only). Same weights as the Gemma in our data, served by Google.
GOOGLE_DATA = {"gemma-3-27b-it": "google/gemma-3-27b-it", "gemma-3-12b-it": "google/gemma-3-12b-it"}
# Google no longer serves Gemma 3, only Gemma 4, which is not in our data. A Gemma 4 answer is compared with our prediction for the closest
# LLM in our data (Gemma 3 27B) as a REFERENCE only: the app labels it and leaves it out of its totals. 26B-A4B first: faster (21-28 s vs
# 44-78 s for 31B in our test) and less often busy on the free tier.
GOOGLE_REF = {"gemma-4-26b-a4b-it": "google/gemma-3-27b-it", "gemma-4-31b-it": "google/gemma-3-27b-it"}
CAP = {"gpqa": 32768}            # answer cap in tokens, as in the ML.ENERGY runs (chat and code: 4096)
CHAT_CAP = 4096

# Ollama tag -> LLM in our data, with that LLM's default sampling (its generation_config). Only these tags can be compared.
OLLAMA_DATA = {
    "llama3.1:8b": "meta-llama/Llama-3.1-8B-Instruct", "llama3.1:70b": "meta-llama/Llama-3.1-70B-Instruct",
    "llama3.3:70b": "meta-llama/Llama-3.3-70B-Instruct", "qwen3:8b": "Qwen/Qwen3-8B", "qwen3:14b": "Qwen/Qwen3-14B",
    "qwen3:32b": "Qwen/Qwen3-32B", "gemma3:12b": "google/gemma-3-12b-it", "gemma3:27b": "google/gemma-3-27b-it",
    "gpt-oss:20b": "openai/gpt-oss-20b", "gpt-oss:120b": "openai/gpt-oss-120b"}
SAMPLING = {"meta-llama": dict(temperature=0.6, top_p=0.9), "Qwen": dict(temperature=0.6, top_p=0.95, top_k=20),
            "google": dict(temperature=1.0, top_p=0.95, top_k=64), "openai": dict(temperature=1.0, top_p=1.0)}
# names some API providers use for the LLMs in our data (after the generic matching below fails)
ALIASES = {"deepseek-chat-v3.1": "deepseek-ai/DeepSeek-V3.1", "deepseek-v3.1": "deepseek-ai/DeepSeek-V3.1",
           "deepseek-r1-0528": "deepseek-ai/DeepSeek-R1-0528", "llama-4-maverick": "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
           "llama-4-scout": "meta-llama/Llama-4-Scout-17B-16E-Instruct"}


def _norm(s): return re.sub(r"[^a-z0-9.]+", "-", s.lower().split("/")[-1]).strip("-")


def data_model(provider, name):
    """The LLM in our data that this provider's model is, or None (then there is nothing to compare with)."""
    if provider == "ollama": return OLLAMA_DATA.get(name)
    if provider == "google": return GOOGLE_DATA.get(name) or GOOGLE_REF.get(name)
    if provider in ("openai", "anthropic"): return None        # closed models: not in the ML.ENERGY data
    if name in OLLAMA_DATA: return OLLAMA_DATA[name]            # an OpenAI-compatible server that uses Ollama's names
    n = _norm(name).removesuffix("-fp8"); ours = {_norm(m): m for m in core.models() if not m.endswith("-FP8")}
    return ours.get(n) or ALIASES.get(n)


# ---------------- which providers and models are available now ----------------
def _ollama_models():
    tags = [m["name"] for m in requests.get(OLLAMA + "/api/tags", timeout=3).json()["models"]]
    return [t for t in tags if t in OLLAMA_DATA] + [t for t in tags if t not in OLLAMA_DATA]


def _google_headers():   # the key goes in a header, never in the URL, so it cannot show up in an error message or a log
    return {"x-goog-api-key": GOOGLE_KEY(), "content-type": "application/json"}


def _google_models():
    r = requests.get(GOOGLE + "/models", headers=_google_headers(), params={"pageSize": 1000}, timeout=(3, 5)); r.raise_for_status()
    have = {m["name"].split("/")[-1] for m in r.json().get("models", [])}
    return [m for m in list(GOOGLE_DATA) + list(GOOGLE_REF) if m in have]   # Gemma 3 (in our data) if served, else Gemma 4 as a reference


def is_reference(provider, name):
    return provider == "google" and name in GOOGLE_REF


def _openai_client(compat=False):
    from openai import OpenAI
    if compat: return OpenAI(base_url=os.environ["OPENAI_COMPAT_BASE_URL"], api_key=os.environ.get("OPENAI_COMPAT_API_KEY", "none"))
    return OpenAI()


def _openai_models():
    ids = [m.id for m in _openai_client().models.list()]
    chat = [i for i in ids if re.match(r"^(gpt-|o\d|chatgpt)", i) and not re.search(r"audio|realtime|transcribe|tts|image|search|embedding", i)]
    return sorted(chat, reverse=True)


def _anthropic_models():
    import anthropic
    return [m.id for m in anthropic.Anthropic().models.list()]


def _compat_models():
    ids = [m.id for m in _openai_client(compat=True).models.list()]
    return sorted(ids, key=lambda i: (data_model("compat", i) is None, i))   # the ones in our data first


PROVIDERS = {
    "ollama": dict(name="Local (Ollama)", ready=lambda: True, list=_ollama_models, setup="install Ollama and `ollama pull llama3.1:8b`"),
    "openai": dict(name="OpenAI (ChatGPT)", ready=lambda: bool(os.environ.get("OPENAI_API_KEY")), list=_openai_models,
                   setup="set OPENAI_API_KEY before starting the predictor service"),
    "anthropic": dict(name="Anthropic (Claude)", ready=lambda: bool(os.environ.get("ANTHROPIC_API_KEY")), list=_anthropic_models,
                      setup="set ANTHROPIC_API_KEY before starting the predictor service"),
    "google": dict(name="Google AI Studio (Gemma)", ready=lambda: bool(GOOGLE_KEY()), list=_google_models,
                   setup="set GEMINI_API_KEY (a free key from aistudio.google.com) before starting the predictor service"),
    "compat": dict(name="OpenAI-compatible API", ready=lambda: bool(os.environ.get("OPENAI_COMPAT_BASE_URL")), list=_compat_models,
                   setup="set OPENAI_COMPAT_BASE_URL (e.g. https://openrouter.ai/api/v1) and OPENAI_COMPAT_API_KEY"),
}


LIST_WAIT = 6        # seconds: a provider that cannot list its models by then counts as unreachable (e.g. no internet)
LIST_CACHE = 30      # seconds: the page asks on every rerun, so reuse the last answer for a while
_listed = {"at": 0.0, "out": None}


def _row(key, p):
    row = dict(id=key, name=p["name"], ready=False, models=[], setup=p["setup"], error=None)
    if p["ready"]():
        ms = p["list"]()
        row.update(ready=True, models=[dict(id=m, data_model=(d := data_model(key, m)), tasks=core.tasks_of(d) if d else [],
                                            reference=is_reference(key, m)) for m in ms])
    return row


def providers():
    """Which providers and models are available now. All providers are asked at the same time, each for at most LIST_WAIT seconds, so a
    provider that cannot be reached (no internet, Ollama not running) never holds up the others or the page."""
    if _listed["out"] is not None and time.time() - _listed["at"] < LIST_CACHE: return _listed["out"]
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(len(PROVIDERS)); futs = {k: ex.submit(_row, k, p) for k, p in PROVIDERS.items()}
    out, t0 = [], time.time()
    for k, f in futs.items():
        p = PROVIDERS[k]
        try:
            out.append(f.result(timeout=max(0.1, LIST_WAIT - (time.time() - t0))))
        except Exception as e:
            why = "not reachable within %d s (no internet, or the service is not running)" % LIST_WAIT if type(e).__name__ == "TimeoutError" else f"{type(e).__name__}: {e}"
            out.append(dict(id=k, name=p["name"], ready=False, models=[], setup=p["setup"], error=why[:300]))
    ex.shutdown(wait=False, cancel_futures=True)
    _listed.update(at=time.time(), out=dict(providers=out))
    return _listed["out"]


# ---------------- one run ----------------
def _run_ollama(text, name, dm, task, seed):
    think = task == "gpqa"
    opts = dict(SAMPLING.get(dm.split("/")[0], {}) if dm else {}, num_predict=CAP.get(task, CHAT_CAP), num_ctx=36000 if think else 8192)
    if seed is not None: opts["seed"] = int(seed)
    body = dict(model=name, messages=[dict(role="user", content=text)], stream=False, options=opts)
    if name.startswith("qwen3"): body["think"] = think          # Qwen3 thinks on reasoning requests only, as in the data
    r = requests.post(OLLAMA + "/api/chat", json=body, timeout=3600); r.raise_for_status(); r = r.json()
    msg = r.get("message", {})
    return dict(real=int(r.get("eval_count") or 0), reasoning_tokens=None, capped=r.get("done_reason") == "length",
                answer=msg.get("content", ""), thinking=msg.get("thinking") or "")


def _run_google(text, name, dm, task):
    sp = SAMPLING["google"]   # Gemma's default sampling (its generation_config), as in the ML.ENERGY runs
    cfg = dict(temperature=sp["temperature"], topP=sp["top_p"], topK=sp["top_k"], maxOutputTokens=CAP.get(task, CHAT_CAP))
    if name.startswith("gemma-4"): cfg["thinkingConfig"] = dict(thinkingLevel="minimal")   # Gemma 4 can think, Gemma 3 cannot: keep it off
    body = dict(contents=[dict(role="user", parts=[dict(text=text)])], generationConfig=cfg)
    for attempt in range(4):   # the free tier often answers 503 ("high demand") for a few seconds: wait and retry
        r = requests.post(f"{GOOGLE}/models/{name}:generateContent", headers=_google_headers(), json=body, timeout=600)
        if r.status_code != 503: break
        time.sleep(5 * (attempt + 1))
    if r.status_code == 503: raise RuntimeError("Google's free service is busy right now (503). Try again in a minute, or choose Offline.")
    if not r.ok: raise RuntimeError(f"Google AI Studio answered {r.status_code}: {r.text[:200]}")
    r = r.json(); c = (r.get("candidates") or [{}])[0]; parts = c.get("content", {}).get("parts", [])
    u = r.get("usageMetadata", {})
    return dict(real=int(u.get("candidatesTokenCount") or 0) + int(u.get("thoughtsTokenCount") or 0), reasoning_tokens=u.get("thoughtsTokenCount"),
                capped=c.get("finishReason") == "MAX_TOKENS", answer="".join(p.get("text", "") for p in parts if not p.get("thought")),
                thinking="".join(p.get("text", "") for p in parts if p.get("thought")))


def _run_openai(text, name, task, compat):
    c = _openai_client(compat)
    kw = dict(model=name, messages=[dict(role="user", content=text)])
    kw["max_tokens" if compat else "max_completion_tokens"] = CAP.get(task, CHAT_CAP)
    r = c.chat.completions.create(**kw)
    u = r.usage; det = getattr(u, "completion_tokens_details", None)
    msg = r.choices[0].message
    return dict(real=int(u.completion_tokens), reasoning_tokens=getattr(det, "reasoning_tokens", None) if det else None,
                capped=r.choices[0].finish_reason == "length", answer=msg.content or "",
                thinking=getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or "")


def _run_anthropic(text, name, task):
    import anthropic
    # Default settings of the model (thinking is adaptive where the model decides). No refusal fallback on purpose: a fallback would
    # answer with another model, and the length would no longer belong to the model that was picked.
    with anthropic.Anthropic().messages.stream(model=name, max_tokens=CAP.get(task, CHAT_CAP),
                                               messages=[dict(role="user", content=text)]) as s:
        m = s.get_final_message()
    answer = "".join(b.text for b in m.content if b.type == "text")
    thinking = "".join(getattr(b, "thinking", "") or "" for b in m.content if b.type == "thinking")
    if m.stop_reason == "refusal": answer = answer or "(the model declined to answer)"
    return dict(real=int(m.usage.output_tokens), reasoning_tokens=None, capped=m.stop_reason == "max_tokens", answer=answer, thinking=thinking)


def _one(provider, name, text, dm, task, seed):
    if provider == "ollama": return _run_ollama(text, name, dm, task, seed)
    if provider == "google": return _run_google(text, name, dm, task)
    if provider in ("openai", "compat"): return _run_openai(text, name, task, provider == "compat")
    if provider == "anthropic": return _run_anthropic(text, name, task)
    raise ValueError(provider)


def run(provider, name, text, task="lm-arena-chat", seed=None, runs=1):
    """runs > 1: the LLM answers the same prompt several times (one after another) and the MEDIAN length is compared with the prediction.
    LLMs sample their answers, so the same prompt gets a different length each time (in our tests, 123 and 546 tokens for one prompt on
    the same LLM); the prediction is the typical (median) length, so the median of several answers is the fairer comparison."""
    dm = data_model(provider, name)
    comparable = bool(dm) and task in core.tasks_of(dm)
    pr = core.predict(text, [dm], task)["rows"][0] if comparable else None     # predicted before generating, from the prompt only
    t = time.time()
    outs = [_one(provider, name, text, dm, task, None if seed is None else int(seed) + i) for i in range(runs)]
    lengths = [o["real"] for o in outs]
    mid = sorted(range(runs), key=lambda i: lengths[i])[runs // 2]   # the run with the median length (runs is odd): its answer is shown
    out = dict(outs[mid], real=lengths[mid], capped=any(o["capped"] for o in outs))
    res = dict(provider=provider, provider_name=PROVIDERS[provider]["name"], model=name, data_model=dm, task=task, comparable=comparable,
               seconds=round(time.time() - t, 1), runs=runs, run_lengths=lengths, reference=is_reference(provider, name), **out)
    if not dm:
        res["why_not"] = f"No training data for {name}: our data has only the 27 open LLMs of the ML.ENERGY Benchmark, so there is no prediction to compare with."
    elif not comparable:
        res["why_not"] = f"{core.short(dm)} has no {task} requests in our data, so there is no prediction to compare with."
    elif not pr["covered"]:   # the prompt does not look like this request type (core.looks_like): no training data has this combination
        res["comparable"], pr = False, None
        res["why_not"] = f"No prediction to compare with: this prompt does not look like a {task} request in our training data."
    if pr:
        real = max(res["real"], 1)
        res.update(pred=pr["pred"], lo=pr["lo"], hi=pr["hi"], ratio=real / pr["pred"],
                   within2x=bool(abs(np.log(real / pr["pred"])) < np.log(2)), in_range=bool(pr["lo"] <= real <= pr["hi"]))
    return res
