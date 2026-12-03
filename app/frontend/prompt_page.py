# Page 1: predict how long a typed prompt's answer will be on each model. Opened through app.py.
# Lengths come from the predictor service (POST /api/predict).
import pandas as pd, streamlit as st, altair as alt
from common import api_get, api_post, api_live
import evidence
# Chat examples are real LMArena prompts the model never saw, so gemma-3-27b-it's recorded answer length shows next to the prediction.
# LMArena has no answers with thinking on, so the reasoning example is a GPQA-style question (like the reasoning data).
EXAMPLES = {
    "short": "please tell me a joke about card payments",
    "long": "What might methane-based life look like, and how might abiogenesis work at the temperature ranges needed for liquid methane?",
    "code": "Show me basic example of linked list impl in C++.",
    "reason": "What is the correct answer to the following question: A particle of mass m moves in a one-dimensional potential "
              "V(x) = k x^4. How does the energy of the n-th level scale with n for large n?\n\nChoices:\n(A) n^(4/3)\n(B) n^2\n(C) n^(2/3)\n(D) n",
    # code completion requests come from an editor in fill-in-the-middle format (the code before and after the gap), like the training data
    "fim": "<|fim_prefix|>import json\n\ndef load_config(path):\n    with open(path) as f:\n        <|fim_suffix|>\n    return cfg\n\n"
           "if __name__ == '__main__':\n    print(load_config('config.json'))\n<|fim_middle|>",
}
T = dict(
    title="How long will the answer be?",
    intro="Paste a prompt to see how long each model's answer is likely to be. "
          "Knowing which answers will be short lets a server answer them first; the **Scheduling advisor** checks whether that pays off on your server.",
    examples="Try an example:", ex={"short": "Short question", "long": "Long explanation", "code": "Coding question", "reason": "Reasoning question",
                                      "fim": "Editor code completion"},
    prompt="Prompt", placeholder="Type or paste a prompt...", models="Models to compare (up to 6)",
    models_help="Only models with training data for the detected request type are listed.",
    empty="Type a prompt above, or pick an example.", no_models="Pick at least one model to compare.",
    chart="Predicted answer length",
    chart_cap="**●** typical length (half of real answers are shorter, half longer) · **━** likely range (8 out of 10 real answers fall inside){real}. "
              "1 token ≈ 0.75 English words.",
    chart_real=" · <span style='color:#eb6834'>**◆**</span> real answer on LMArena",
    summary_many="**{hi}** will likely write the longest answer: about **{hi_n:,} tokens** (≈ {hi_w:,} words). "
                 "**{lo}** the shortest: about **{lo_n:,} tokens** (≈ {lo_w:,} words).",
    summary_one="**{hi}** will likely answer with about **{hi_n:,} tokens** (≈ {hi_w:,} words).",
    pred_time="Predicted in {ms:.0f} ms on this app's CPU (about {one:.0f} ms per request for one model).",
    x_axis="Answer length (tokens, log scale)",
    pred_col="Typical length (tokens)",
    req_type="Request type",
    req_help="Detected from the prompt by a classifier trained on our prompts (99.7% right on prompts it never saw). In our data each kind "
    "of prompt was sent one way only: multiple-choice science questions with thinking on, editor-format code as code completion, and "
    "everything else as chat with thinking off. The other thinking mode has no training data for that kind of prompt, so it cannot be chosen.",
    detected="**{t}**, detected from the prompt",
    detected_none="Detected from the prompt once you type one.",
    live_no_fit="None of the {where} LLMs has training data for {t} requests, so there is nothing to check here.",
    arena_col="Real answer on LMArena (tokens)",
    arena_note="**This prompt is in the public LMArena dataset**, which our model never saw: the orange diamond is the real answer recorded "
               "there. LMArena answers run about 1.4x longer than in our training data (the ML.ENERGY Benchmark, recorded on vLLM servers), "
               "probably because the two platforms run the same LLMs with different settings.",
    live="Check with a real LLM",
    live_intro="Send this prompt to a real LLM now and compare the length of its answer with our prediction. The prediction is made "
               "first, from the prompt only, just as a server would before generating.",
    live_prov="Where to run it", live_model="LLM", live_btn="Run on this LLM",
    live_runs="Runs", live_runs_fmt={1: "1 run", 3: "3 runs (median)"},
    live_runs_help="An LLM samples its answer, so the same prompt gets a different length each time (in our tests up to 4x apart). "
                   "Our prediction is the typical (median) length, so the median of 3 answers is the fairer comparison; 1 run is faster. "
                   "Running the LLM in 4-bit on this machine (our data: full precision) changes lengths much less: on prompts from our "
                   "data, local answers were as long as the recorded ones (median ratio 1.03).",
    live_mode="Run the check", live_modes={"offline": "Offline (not available on Streamlit Cloud)", "online": "Online (Google, free)"},
    live_eta="Expected: about **{n:,} tokens**{x}, roughly **{t}** {where} ({v:.0f} tokens/s{src}).",
    live_eta_where={"offline": "on this computer", "online": "online"}, live_eta_src_m=", measured on earlier runs here",
    live_eta_src_d=", typical on a laptop" , live_eta_x={1: "", 3: " per run, 3 runs"},
    live_slow="This will take a while. For a demo, use a shorter chat prompt.",
    live_mode_help="Offline: an LLM from our data runs in Ollama on this computer, the same model as in our data. Online: Google's free "
                   "API, which now serves Gemma 4, a newer version than the Gemma 3 in our data, so its result is a reference only.",
    live_off_none="Offline models run in Ollama on this computer. Streamlit Community Cloud cannot run them (about 2.7 GB of memory, while "
                  "an 8B model needs about 5 GB), so use the local version of the app for an offline check, or choose Online.",
    live_on_none="Online checks need a free Google AI Studio key (GEMINI_API_KEY) on the predictor service.",
    live_down="{p} cannot be reached right now (no internet connection?). Try again later, or choose the other option.",
    live_ref_lab="reference: compared with {m} (our data)",
    live_ref_note="**Reference only.** Google serves Gemma 4, a newer version than the Gemma 3 in our data, so this compares our "
                  "{m} prediction with a Gemma 4 answer. It is not counted in the totals below.",
    live_hist_ref="Reference checks with a newer model than our data are listed but not counted.",
    live_in="in our data: {m}",
    live_wait="{m} is writing its answer{s}… (about half a minute per answer on a laptop; reasoning can take several minutes)",
    live_wait_on="{m} is writing its answer{s}… (online: usually 20–60 s per answer; when Google's free service is busy it is retried)",
    live_wait_s={1: "", 3: "s, 3 times one after another"},
    live_pred="Our prediction", live_real="Real answer", live_len="Length", live_len3="Length (median of 3 runs)", live_each="Each run: {v} tokens. The answer below is the one with the median length.", live_ratio="Real ÷ predicted",
    # one answer is one random sample, so a single check is judged against what the prediction itself claims (the likely range holds the
    # real length 8 times in 10), and "within 2x" is shown with the rate expected on unseen prompts (about 6 in 10; 验证.md §9.8, 9.16, 9.17)
    live_rin="✅ The real length, **{real:,} tokens**, is inside the likely range ({lo:,.0f} – {hi:,.0f}). The range is drawn so that about "
             "8 in 10 real answers fall inside it.",
    live_rout="The real length, **{real:,} tokens**, is outside the likely range ({lo:,.0f} – {hi:,.0f}). The range is drawn so that about "
              "8 in 10 real answers fall inside it, so about 2 in 10 fall outside; compare the counts over several checks below.",
    live_2x="Real ÷ predicted: **{ratio:.2f}x**, {w2}. On prompts it never saw, about 6 in 10 of our predictions are within 2x "
            "(fewer for very short prompts).",
    live_ok2="within 2x", live_bad2="not within 2x",
    live_capped="The answer hit the {cap:,}-token cap, so the real length is at least this.",
    live_answer="Real answer", live_meta="Written by {m} on {p} in {t}. Tokens are counted by the provider, thinking included.",
    live_thinking="It thought first ({n:,} characters, counted in the real length); below is only the final answer.",
    live_hist="All live checks in this session",
    live_hist_sum="Inside the likely range: **{r} of {n}** (expected about 8 in 10) · within 2x: **{k} of {n}** (expected about 6 in 10).",
    live_hist_cols=dict(prompt="Prompt (start)", llm="LLM", type="Request type", pred="Predicted", real="Real", runs="Runs", ratio="Real ÷ predicted", rng="In range", w2="Within 2x"),
    live_note="Token counts come from the provider, thinking included. Local LLMs run 4-bit in Ollama (our data: full precision), and one "
              "answer is one sample, so expect some difference even for the same LLM.",
    tasks={"lm-arena-chat": "Chat (thinking off)", "gpqa": "Reasoning (thinking on)", "sourcegraph-fim": "Code completion"},
    tnames={"lm-arena-chat": "chat", "gpqa": "reasoning", "sourcegraph-fim": "code completion"}, tok="tokens")

info = api_get("predictor", "/models")
# typical generation speed (tokens/s) for the time estimate before a live run, until this session has measured its own (验证.md §9.35)
LIVE_SPEED = {"llama3.1:8b": 11, "qwen3:8b": 8, "gemma-4-26b-a4b-it": 40, "gemma-4-31b-it": 22}
st.title(T["title"])
st.markdown(T["intro"])

st.session_state.setdefault("prompt_text", "")
def use_example(k): st.session_state.prompt_text = EXAMPLES[k]   # the request type follows from the prompt
cols = st.columns([1.1, 1, 1.1, 1.1, 1.3, 1.5])
cols[0].markdown(f"<div style='padding-top:0.45rem'>{T['examples']}</div>", unsafe_allow_html=True)
for c, k in zip(cols[1:6], EXAMPLES):
    c.button(T["ex"][k], on_click=use_example, args=(k,), width="stretch")
text = st.text_area(T["prompt"], key="prompt_text", height=100, placeholder=T["placeholder"])
c_type, c_models = st.columns([1.5, 2])   # side by side, so the result starts higher on the screen
# The request type is detected from the prompt (a classifier on the prompt text, core.looks_like; 验证.md §9.34), not chosen: in our data
# each kind of prompt was sent one way only, so the detected type is the one combination of prompt and request type that has training
# data. The thinking mode follows from it (on for reasoning, off otherwise); the other mode has no data for that prompt, so it is not offered.
look = api_post("predictor", "/predict", {"text": text, "models": info["default_models"][:1]}).get("looks_like") if text.strip() else None
rtype = look["type"] if look else "lm-arena-chat"
tname = T["tnames"][rtype]
c_type.markdown(T["req_type"], help=T["req_help"])
c_type.markdown(T["detected"].format(t=T["tasks"][rtype]) if look else T["detected_none"])
short = lambda m: m.split("/")[1]
# only the models with training data for the detected request type
typed = [m["id"] for m in info["models"] if m.get("typed", True) and rtype in m["tasks"]]
usable = set(typed)
opts = [m for m in typed if m in usable]
# The user's picks are remembered per request type (want_*); the picker shows the ones usable for this prompt, so a model hidden by
# one prompt comes back with the next prompt that suits it.
key, wkey, okey = f"models_{rtype}", f"want_{rtype}", f"opts_{rtype}"
st.session_state.setdefault(wkey, [m for m in info["default_models"] if m in typed][:6] or typed[:4])
want = st.session_state[wkey]
shown = [m for m in want if m in opts][:6]
if not shown and any(m not in opts for m in want):   # every pick is hidden by this prompt: show the usable defaults instead
    shown = [m for m in info["default_models"] if m in opts][:6] or opts[:4]
st.session_state[key], st.session_state[okey] = shown, opts
def on_pick():   # the new picks, plus earlier picks that this prompt hides (they come back later)
    sel = st.session_state[key]
    st.session_state[wkey] = sel + [m for m in st.session_state[wkey] if m not in st.session_state[okey] and m not in sel]
models = c_models.multiselect(T["models"], opts, max_selections=6, format_func=short, key=key, help=T["models_help"], on_change=on_pick)
def stop_here(msg):   # nothing to predict yet: say why, still show how accurate the prediction is, and stop
    st.info(msg); evidence.prediction(); st.stop()
if not text.strip():
    stop_here(T["empty"])
if not models:
    stop_here(T["no_models"])

res = api_post("predictor", "/predict", {"text": text, "models": models, "task": rtype})
allp = pd.DataFrame(res["rows"])
# Show a prediction only where the model has data for this request type: tested with the type held out of training, predictions
# were within 2x only 8-14% of the time (the type is mostly thinking mode on/off, which the prompt does not show; 验证.md §9.25).
allp["has"] = [rtype in seen for seen in allp.seen]
allp["arena"] = [r.get("arena", []) for r in res["rows"]]   # recorded LMArena answers to this exact prompt (empty if it is not one)
allp["fits"] = [r.get("covered", True) for r in res["rows"]]   # the prompt looks like this model's data for this type (core.covered)
p = allp[allp.has & allp.fits].copy()   # the picker already offers only these; kept as a guard
p["Model"] = p["name"]
order = p.sort_values("pred").Model.tolist()
st.subheader(T["chart"])
# one plain sentence first, the chart is the detail
words = lambda n: int(round(n * 0.75, -1))
hi, lo = p.loc[p.pred.idxmax()], p.loc[p.pred.idxmin()]
st.markdown((T["summary_one"] if len(p) == 1 else T["summary_many"]).format(
    hi=hi["name"], hi_n=round(hi.pred), hi_w=words(hi.pred), lo=lo["name"], lo_n=round(lo.pred), lo_w=words(lo.pred)))
has_real = any(len(a) for a in p.arena)
st.caption(T["chart_cap"].format(real=T["chart_real"] if has_real else ""), unsafe_allow_html=True)
y = alt.Y("Model:N", sort=order, title=None, axis=alt.Axis(labelLimit=260, labelFontSize=13))
x = alt.X("lo:Q", scale=alt.Scale(type="log"), title=T["x_axis"], axis=alt.Axis(labelAngle=0, format="~s"))
tip = [alt.Tooltip("Model:N"), alt.Tooltip("pred:Q", format=",.0f", title=T["pred_col"]),
       alt.Tooltip("lo:Q", format=",.0f", title="10%"), alt.Tooltip("hi:Q", format=",.0f", title="90%")]
band = alt.Chart(p).mark_rule(strokeWidth=3, color="#9ec5f4").encode(x=x, x2="hi:Q", y=y, tooltip=tip)
dot = alt.Chart(p).mark_point(filled=True, size=140, color="#2a78d6", opacity=1).encode(x="pred:Q", y=y, tooltip=tip)
lab = alt.Chart(p).mark_text(dy=-12, fontSize=12, color="#52514e").encode(x="pred:Q", y=y, text=alt.Text("pred:Q", format=",.0f"))
real = pd.DataFrame([dict(Model=n, real=v) for n, vs in zip(p.Model, p.arena) for v in vs])
layers = band + dot + lab
if len(real):
    layers += alt.Chart(real).mark_point(shape="diamond", filled=True, size=150, color="#eb6834", opacity=1).encode(
        x="real:Q", y=y, tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("real:Q", format=",.0f", title=T["arena_col"])])
    layers += alt.Chart(real).mark_text(dy=-12, fontSize=12, color="#eb6834").encode(x="real:Q", y=y, text=alt.Text("real:Q", format=",.0f"))
st.altair_chart(layers.properties(height=max(160, 52 * len(p))), width="stretch")
if len(real): st.markdown(T["arena_note"])
sp = api_get("predictor", "/speed", soft=True)
if "predict_ms" in res:
    st.caption(T["pred_time"].format(ms=res["predict_ms"], n=len(p), one=sp["median_ms"] if sp else res["predict_ms"] / len(p)))


# ---------------- live check: run the prompt on a real LLM (through the predictor service, which holds the API keys) ----------------
st.subheader(T["live"])
st.markdown(T["live_intro"])
lv = api_live("predictor", "/live-models", timeout=15)   # the predictor answers within ~6 s even when a provider is unreachable
if lv:
    # Offline = Ollama on this computer (same models as our data); online = API providers (Google: Gemma 4, a reference only). Only LLMs with
    # training data for the detected request type are offered, as in the model picker.
    fits = lambda pv: [m for m in pv["models"] if m["data_model"] in usable]
    live_ok = {pv["id"]: pv for pv in lv["providers"] if pv["ready"] and pv["models"]}
    off_ok = "ollama" in live_ok
    mode = st.segmented_control(T["live_mode"], list(T["live_modes"]), default="offline" if off_ok else "online", format_func=T["live_modes"].get,
                                key="live_mode", help=T["live_mode_help"]) or "offline"
    pool = [live_ok["ollama"]] if mode == "offline" and off_ok else [pv for k, pv in live_ok.items() if k != "ollama"] if mode == "online" else []
    ready = [dict(pv, models=fits(pv)) for pv in pool if fits(pv)]
    down = [pv for pv in lv["providers"] if pv.get("error") and (pv["id"] == "ollama") == (mode == "offline")]   # set up, but not answering
    if not pool and down and mode == "online":
        st.info(T["live_down"].format(p=" / ".join(pv["name"] for pv in down)))
    elif not pool:
        st.info(T["live_off_none"] if mode == "offline" else T["live_on_none"])
    elif not ready:
        st.info(T["live_no_fit"].format(t=tname, where=mode))
    else:
        c1, c2, c4, c3 = st.columns([1.2, 1.8, 1, 1])
        pid = c1.selectbox(T["live_prov"], [pv["id"] for pv in ready], format_func={pv["id"]: pv["name"] for pv in ready}.get, key=f"live_prov_{mode}")
        pv = next(x for x in ready if x["id"] == pid)
        mods = {m["id"]: m for m in pv["models"]}
        lab = lambda i: f"{i}  ·  " + (T["live_ref_lab"] if mods[i].get("reference") else T["live_in"]).format(m=short(mods[i]["data_model"]))
        mid = c2.selectbox(T["live_model"], list(mods), format_func=lab, key=f"live_model_{pid}")
        n_runs = c4.segmented_control(T["live_runs"], [1, 3], default=1, format_func=T["live_runs_fmt"].get, key="live_n", help=T["live_runs_help"]) or 1
        c3.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        go = c3.button(T["live_btn"], type="primary", width="stretch")
        # how long it will take: our predicted length / the LLM's speed (measured on earlier runs of this LLM here, else typical: our tests
        # on an M2 laptop and Google's free tier; 验证.md §9.35)
        dm = mods[mid]["data_model"]
        guess = api_post("predictor", "/predict", {"text": text, "models": [dm], "task": rtype})["rows"][0]["pred"]
        done = [x for x in st.session_state.get("live_runs", []) if x["model"] == mid and x["seconds"] > 0 and x["real"] > 0]
        speed = sum(x["real"] * x.get("runs", 1) for x in done) / sum(x["seconds"] for x in done) if done else LIVE_SPEED.get(mid, 10)
        secs = guess * n_runs / speed
        st.caption(T["live_eta"].format(n=round(guess), x=T["live_eta_x"][n_runs], t=f"{secs:.0f} s" if secs < 90 else f"{secs / 60:.0f} min",
                                        where=T["live_eta_where"][mode], v=speed, src=T["live_eta_src_m"] if done else T["live_eta_src_d"]))
        if secs > 180: st.warning(T["live_slow"])
        if go:
            with st.spinner(T["live_wait_on" if mode == "online" else "live_wait"].format(m=mid, s=T["live_wait_s"][n_runs])):
                r = api_live("predictor", "/run-live", {"text": text, "provider": pid, "model": mid, "task": rtype, "runs": n_runs})
            if r:
                st.session_state.setdefault("live_runs", []).append(dict(r, prompt=text))
                st.session_state["live_last"] = len(st.session_state["live_runs"]) - 1
        runs = st.session_state.get("live_runs", [])
        last = runs[st.session_state["live_last"]] if runs and "live_last" in st.session_state else None
        if last and last["prompt"] == text:   # the result of the last run, while its prompt is still in the box
            # visible: our prediction and a one-line verdict; the real answer (its length and text) is folded below
            if last.get("reference"): st.info(T["live_ref_note"].format(m=short(last["data_model"])))
            if last["comparable"]:
                st.metric(T["live_pred"], f"{last['pred']:,.0f} {T['tok']}")
                (st.success if last["in_range"] else st.warning)((T["live_rin"] if last["in_range"] else T["live_rout"]).format(
                    real=last["real"], lo=last["lo"], hi=last["hi"]))
                st.caption(T["live_2x"].format(ratio=last["ratio"], w2=T["live_ok2"] if last["within2x"] else T["live_bad2"]))
            else:
                st.warning(last["why_not"])
            with st.expander(T["live_answer"]):
                many = last.get("runs", 1) > 1
                st.metric(T["live_len3"] if many else T["live_len"], f"{last['real']:,} {T['tok']}")
                if many: st.caption(T["live_each"].format(v=" / ".join(f"{v:,}" for v in last["run_lengths"])))
                secs = last["seconds"]
                st.caption(T["live_meta"].format(m=last["model"], p=last["provider_name"], t=f"{secs:.0f} s" if secs < 120 else f"{secs / 60:.1f} min"))
                if last["capped"]: st.caption(T["live_capped"].format(cap=32768 if last["task"] == "gpqa" else 4096))
                if last.get("thinking"): st.caption(T["live_thinking"].format(n=len(last["thinking"])))
                st.markdown(last["answer"] or "—")
        if runs:
            st.markdown(f"**{T['live_hist']}**")
            hc = T["live_hist_cols"]
            st.dataframe(pd.DataFrame({
                hc["prompt"]: [x["prompt"][:60] + ("…" if len(x["prompt"]) > 60 else "") for x in runs],
                hc["llm"]: [f"{x['model']} · {x['provider_name']}" + (" (reference)" if x.get("reference") else "") for x in runs],
                hc["type"]: [T["tnames"][x["task"]] for x in runs],
                hc["pred"]: [f"{x['pred']:,.0f}" if x["comparable"] else "no data" for x in runs],
                hc["real"]: [f"{x['real']:,}" for x in runs],
                hc["runs"]: [x.get("runs", 1) for x in runs],
                hc["ratio"]: [f"{x['ratio']:.2f}x" if x["comparable"] else "—" for x in runs],
                hc["rng"]: [("yes" if x["in_range"] else "no") if x["comparable"] else "—" for x in runs],
                hc["w2"]: [("yes" if x["within2x"] else "no") if x["comparable"] else "—" for x in runs]}), hide_index=True, width="stretch")
            comp = [x for x in runs if x["comparable"] and not x.get("reference")]   # reference checks (newer model) are not counted
            if comp: st.caption(T["live_hist_sum"].format(r=sum(x["in_range"] for x in comp), k=sum(x["within2x"] for x in comp), n=len(comp)))
            if any(x.get("reference") for x in runs): st.caption(T["live_hist_ref"])
        st.caption(T["live_note"])

evidence.prediction()
