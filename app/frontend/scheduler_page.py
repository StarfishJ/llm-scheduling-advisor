# Page 2: scheduling advisor. Opened through app.py.
# The simulation and the recommendation run in the scheduler service: POST /api/simulate (see app/scheduler/openapi.yaml).
import numpy as np, pandas as pd, streamlit as st, altair as alt
from common import api_get, api_post
import evidence

RULE_KEYS = ["short-first", "aging", "cap60", "cap120"]
PRED_KEYS = ["pred_ml", "pred_lookup", "output_len"]

T = dict(
    title="Should you reorder requests?",
    intro="Servers answer requests in arrival order, so one long answer holds up many short ones. "
          "We **predict each answer's length** and let short ones go first. Is it worth it on your server?",
    server="Your server", model="Model", gpu="GPUs", gpu_fmt="{n}x {g}",
    slots_lbl="Concurrency limit",
    gpu_help="Each GPU type and count that was measured for this model.",
    slots_help="How many requests the server works on at the same time (vLLM's max_num_seqs). Default: the measured setting closest "
               "to vLLM's default (1,024). A lower limit means longer queues, so ordering matters more. Only limits measured for every "
               "request type in your traffic are listed.",
    no_limit="No concurrency limit on these GPUs was measured for every request type in this traffic mix. Pick other GPUs or change the mix.",
    share_help="Set this to your own traffic. Default {d}%: the share of reasoning requests in the benchmark measurements for this model.",
    traffic="Your traffic", share_one="{t} share (%), rest is {c}", one_task="This model only has **{t}** requests in the data.",
    pattern="Arrivals", steady="One by one", burst="All at once",
    pattern_help="All at once: every request is sent together at the start, like a batch job. This is how the real measurements were made, "
                 "so it is the setting we could check. One by one: requests keep arriving at random times, like live traffic (a Poisson "
                 "process, the usual model of independent users), on average at the arrival rate below; simulated only. Either way the "
                 "requests are real ML.ENERGY requests of this model, drawn at random in your traffic mix, and each one's predicted "
                 "length comes from a model that never saw its prompt.",
    busy="Arrival rate (% of what the server can finish)",
    busy_help="What the server can finish = the most requests per minute this model, GPU setup and traffic mix can complete. "
              "At 50%, requests arrive half that fast and a queue rarely forms; near 100%, a queue builds up. Ordering only helps when there is a queue.",
    busy_rate="Requests arrive at random times, on average about **{a:.1f}** per minute; this server can finish at most about **{c:.1f}** per minute.",
    fair="Limit on the longest wait", tol="× today's longest wait",
    tol_help="The longest wait is how long the unluckiest request waits before it starts. Letting short requests go first makes some long "
             "ones wait longer. 1.0x = nobody may wait longer than the longest wait today (arrival order); 1.5x = up to 50% longer. A longest "
             "wait at most 1 second longer than today always counts as fair: with almost no queue a ratio means nothing.",
    tol_now="Today the unluckiest request waits **{w}**; with this limit, at most **{a}**.",
    run="Run simulation",
    zero="Traffic shares add up to 0%. Give at least one request type a share.", spin="Simulating every option on real requests (large GPU setups take up to ~15 s)...",
    changed="Settings changed. Click **Run simulation** to update the results below (they are for the previous settings).",
    rec="Recommendation",
    keep="**Keep arrival order.** Nothing is at least 2% faster: the queue is too short for ordering to matter.",
    keep_fair="**Keep arrival order.** Reordering could be up to **{pct:.0%} faster**, but only by making the unluckiest request wait "
              "longer than your limit allows. Raise the limit in the sidebar to allow it.",
    use="**Reorder with our prediction:** {how}. Requests finish **{pct:.0%} faster** on average (± {se} from simulation randomness), and nobody waits longer than your limit.",
    how={"short-first": "let the requests predicted to be shortest go first",
         "aging": "let the requests predicted to be shortest go first, and raise a request's priority the longer it waits",
         "cap60": "let the requests predicted to be shortest go first, but anyone waiting over 60 s goes to the front",
         "cap120": "let the requests predicted to be shortest go first, but anyone waiting over 120 s goes to the front"},
    presets="Not sure what to set? Start from a typical case (you can change everything in the sidebar):",
    preset_names={"batch": "Overnight batch job", "busy": "Busy live service", "quiet": "Quiet live service"},
    preset_help={"batch": "A batch of 2,048 requests sent together, like an offline job. Checked against real measurements.",
                 "busy": "Requests keep arriving at 95% of what the server can finish, with a low concurrency limit (16), so a queue forms. Simulated only.",
                 "quiet": "Requests arrive at 60% of what the server can finish, so there is rarely a queue. Simulated only."},
    run_for="Results for: {m} · {g} · concurrency limit {b} · {mix} · {arr} · longest wait up to {tol:.1f}× today's",
    arr_burst="batch of {n:,} requests", arr_steady="one by one at {l}% of capacity on average",
    col_metric="", col_fcfs="Arrival order (today)", col_best="Recommended",
    m_avg="Average time to finish", m_p90="90% finish within", m_wait="Longest wait", m_10s="Start within 10 s",
    gain="Average time to finish, by ordering rule", base_lab="Arrival order (today)",
    gain_help="How each rule picks the next request when a slot frees up:\n\n"
              "- **Shortest first**: the one predicted to be shortest. Fastest on average, but a long request can be passed over again and again.\n"
              "- **Short first, waiting raises priority** (aging; known as Highest Response Ratio Next): the highest score "
              "1 + waiting time ÷ predicted length, both counted in token steps. Short requests' scores rise fast, so they usually go "
              "first, but a long request's score keeps growing while it waits, so it is never stuck.\n"
              "- **Short first, 60 s / 120 s wait cap**: shortest first, except that anyone who has waited longer than the cap goes first.\n\n"
              "Arrival order is what servers do today. Each rule uses our predicted lengths; the same rules with the true length (the best "
              "any prediction could do) are in **Numbers for every option**.",
    gain_cap="Shorter bar = requests finish sooner on average. ★ = recommended. ⚠ = the unluckiest request would wait longer than **{a}** "
             "(your limit, set in the sidebar). Hover over a bar for its longest wait.",
    flat="Every option finishes requests within 1% of arrival order: requests rarely wait here, so the order makes no difference.",
    x_axis="Average time to finish ({u})", over="⚠",
    single="One request type only, so the lookup cannot tell requests apart and equals arrival order.",
    all_nums="Numbers for every option",
    t_usable="Options you can use", t_usable_cap="Fastest first. Grey = the unluckiest request waits longer than {a} (your limit).",
    t_ref="For reference only", t_ref_cap="Not usable on a real server: the lookup needs the task type; the true length is known only afterwards.",
    short={"pred_ml": "Prediction", "pred_lookup": "Lookup", "output_len": "True length"},
    st_rec="★ Recommended", st_ok="✓ within limit", st_over="⚠ waits too long", st_base="baseline (today)",
    cols=dict(option="Option", status="Status", mean_lat="Average time (s)", faster="Faster than arrival order", max_wait="Longest wait (s)",
              wait_rel="Longest wait vs. arrival order", wait_under_10s="Start within 10 s"),
    foot="Simulation details: concurrency limit {b} · {ms:.1f} ms per generated token · {n:,} requests, average of {s} runs with different random samples. "
         "The requests are real ML.ENERGY requests of this model (drawn with replacement in your traffic mix); each predicted length "
         "comes from a model trained without that prompt (5 folds split by prompt).",
    batch="Batch size (requests sent together)", batch_help="All the times grow with this number: the last request waits for everything "
               "before it. 1,024 and 2,048 are the batch sizes of the real benchmark runs.",
    batch_time="The server needs about **{m}** to finish all of them.",
    cost="Predicting takes about **{med:.0f} ms** per request on a CPU and saves **{saved:.1f} s** on average.",
    cost_keep="Predicting takes about **{med:.0f} ms** per request on a CPU.",
    tr_burst="✓ All at once: checked against real measurements (within about 5%)",
    tr_steady="⚠ One by one: simulated (random arrival times), not checked against real data",
    tr_mix="⚠ mixed chat and reasoning: speed estimated",
    tr_opt="⚠ times may be 20–40% too optimistic for this model or code completion",
    rules={"FCFS": "Arrival order", "short-first": "Shortest first", "aging": "Short first, waiting raises priority",
           "cap60": "Short first, 60 s wait cap", "cap120": "Short first, 120 s wait cap"},
    preds={"pred_ml": "Our prediction", "pred_lookup": "Lookup by request type (needs the type)", "output_len": "True length (best possible)", "none": "-"},
    tasks={"lm-arena-chat": "Chat", "gpqa": "Reasoning", "sourcegraph-fim": "Code completion"})
# sched_slots_want: the concurrency limit to pick (the closest one measured for the chosen model and GPUs)
PRESETS = {"batch": dict(sched_pattern="burst", sched_batch=2048, sched_tol=1.5, sched_slots_want=1024),
           "busy": dict(sched_pattern="steady", sched_load=95, sched_tol=1.5, sched_slots_want=16),
           "quiet": dict(sched_pattern="steady", sched_load=60, sched_tol=1.5, sched_slots_want=1024)}

def unit_for(sec):   # the unit that keeps a time readable: s below 2 min, min below 2 h, else h
    return "s" if sec < 120 else "min" if sec < 7200 else "h"


def fmt_t(sec, unit=None):   # seconds -> "45 s", "2.5 min" or "2.1 h"; pass one unit to keep a whole table in the same unit
    unit = unit or unit_for(sec)
    if unit == "s": return f"{sec:.0f} s"
    v = sec / (60 if unit == "min" else 3600)
    return f"{v:.1f} {unit}" if v < 10 else f"{v:.0f} {unit}"


def use_preset(k):   # fill the sidebar with a typical case and run it right away
    st.session_state.update(PRESETS[k]); st.session_state.sched_autorun = True


side_title = lambda txt, where=st.sidebar: where.markdown(f'<p class="side-title">{txt}</p>', unsafe_allow_html=True)

st.title(T["title"])
st.markdown(T["intro"])
st.caption(T["presets"])
for c, k in zip(st.columns(3), PRESETS):
    c.button(T["preset_names"][k], on_click=use_preset, args=(k,), help=T["preset_help"][k], width="stretch")

side_title(T["server"])
models = [m["id"] for m in api_get("scheduler", "/models")["models"]]
model = st.sidebar.selectbox(T["model"], models, index=models.index("Qwen/Qwen3-32B"), key="sched_model", format_func=lambda m: m.split("/")[1])
setup = api_get("scheduler", "/setup", model=model)
# GPU type and count, then the concurrency limit measured on it; default: the setup the scheduler service picks (closest to vLLM's default)
dflt = setup["gpus"][setup["default"]]
combos = list(dict.fromkeys((g["gpu"], g["n"]) for g in setup["gpus"]))
gpu, n_gpus = st.sidebar.selectbox(T["gpu"], combos, index=combos.index((dflt["gpu"], dflt["n"])), format_func=lambda c: T["gpu_fmt"].format(n=c[1], g=c[0]), help=T["gpu_help"])
# only limits measured for every request type in the traffic (reasoning runs out of GPU memory at high concurrency, so those were
# not measured); the traffic share is read from its widget's last value, since the slider sits below
tasks = setup["tasks"]
other = next((t for t in tasks if t != "lm-arena-chat"), None)
data_share = round(100 * setup["data_share"].get(other, 0)) if len(tasks) > 1 else None   # the mix in the measurements
share_now = st.session_state.get(f"sched_share_{model}", data_share)
needed = [t for t in tasks if len(tasks) == 1 or (t == other and share_now > 0) or (t == "lm-arena-chat" and share_now < 100)]
limits = sorted(g["b"] for g in setup["gpus"] if (g["gpu"], g["n"]) == (gpu, n_gpus) and set(needed) <= set(g["tasks"]))
if not limits:
    st.sidebar.warning(T["no_limit"]); st.stop()
# kept in session state so a preset can set it; reset to the closest to 1,024 when the model or GPUs no longer offer the old value
want = st.session_state.pop("sched_slots_want", None)
if want is not None or st.session_state.get("sched_slots") not in limits:
    st.session_state.sched_slots = min(limits, key=lambda b: abs(b - (want or 1024)))
B = st.sidebar.selectbox(T["slots_lbl"], limits, key="sched_slots", help=T["slots_help"])
# defaults live in session state (not in the widgets) so the scenario buttons can set them without a Streamlit warning
for k, v in dict(sched_batch=1024, sched_load=95, sched_tol=1.5).items(): st.session_state.setdefault(k, v)
with st.sidebar.container(border=True):   # not a form: changing "Arrivals" must show / hide the load slider right away
    side_title(T["traffic"], st)
    if len(tasks) > 1:   # every model in the data has at most two request types, so one slider sets the mix
        other = next(t for t in tasks if t != "lm-arena-chat")
        o_share = st.slider(T["share_one"].format(t=T["tasks"][other], c=T["tasks"]["lm-arena-chat"]), 0, 100, data_share, 1,
                            help=T["share_help"].format(d=data_share), key=f"sched_share_{model}")
        mix = ((other, o_share), ("lm-arena-chat", 100 - o_share))
    else:
        st.caption(T["one_task"].format(t=T["tasks"][tasks[0]])); mix = ((tasks[0], 100),)
    # default: all at once, the setting checked against real measurements (the benchmark only sent requests all at once)
    pattern = st.radio(T["pattern"], ["burst", "steady"], format_func=T.get, horizontal=True, help=T["pattern_help"], key="sched_pattern")
    burst = pattern == "burst"
    # all at once: the batch size sets the scale; steady: the arrival rate (the other setting does not apply, so it is hidden)
    cap = api_post("scheduler", "/capacity", dict(model=model, gpu=gpu, n_gpus=n_gpus, slots=B, mix=[dict(task=t, share=v) for t, v in mix]), soft=True)
    if burst:
        batch = st.select_slider(T["batch"], [100, 200, 500, 1024, 2048, 5000], help=T["batch_help"], key="sched_batch")
        load_pct = 95
        if cap: st.caption(T["batch_time"].format(m=fmt_t(batch / cap["per_min"] * 60)))
    else:
        load_pct = st.slider(T["busy"], 50, 99, help=T["busy_help"], key="sched_load")
        if cap: st.caption(T["busy_rate"].format(a=cap["per_min"] * load_pct / 100, c=cap["per_min"]))
    side_title(T["fair"], st)
    tol = st.slider(T["tol"], 1.0, 3.0, step=0.1, format="%.1fx", help=T["tol_help"], key="sched_tol")
    tol_note = st.empty()   # filled in below, once the simulation has given today's longest wait
    submitted = st.button(T["run"], type="primary", width="stretch")

# Simulate only when "Run simulation" is clicked (and once with the defaults on first load). Changing a setting alone does not
# start a run (large setups take ~15 s); the page says the results are for the previous settings instead.
settings = dict(model=model, gpu=gpu, n_gpus=n_gpus, slots=B, mix=[dict(task=t, share=v) for t, v in mix],
                arrivals="burst" if burst else "steady", load_pct=load_pct, tol=tol, **(dict(batch=batch) if burst else {}))
if submitted or st.session_state.pop("sched_autorun", False) or "sched_run" not in st.session_state:
    st.session_state.sched_run = settings
if st.session_state.sched_run != settings:
    st.warning(T["changed"])
with st.container():
    with st.spinner(T["spin"], show_time=True):
        out = api_post("scheduler", "/simulate", st.session_state.sched_run)
    res = pd.DataFrame(out["options"]); fcfs = pd.Series(out["fcfs"]); best = pd.Series(out["best"])
    if st.session_state.sched_run == settings:   # only when the shown results match the sidebar
        tol_note.caption(T["tol_now"].format(w=fmt_t(fcfs.max_wait), a=fmt_t(max(fcfs.max_wait * tol, fcfs.max_wait + 1))))
    # the longest wait allowed by the shown run's limit: tol x today's, or today's + 1 s (core.GRACE_S), whichever is longer
    limit_s = max(fcfs.max_wait * st.session_state.sched_run["tol"], fcfs.max_wait + 1)
    step_s, N, SEEDS = out["step_ms"] / 1000, out["n"], out["seeds"]
    st.subheader(T["rec"])
    r = st.session_state.sched_run   # say which settings these results are for, so a changed sidebar cannot be mistaken for them
    st.caption(T["run_for"].format(m=r["model"].split("/")[1], g=T["gpu_fmt"].format(n=r["n_gpus"], g=r["gpu"]), b=r["slots"],
               mix=", ".join(f"{x['share']}% {T['tasks'][x['task']].lower()}" for x in r["mix"] if x["share"] > 0),
               arr=T["arr_burst"].format(n=r["batch"]) if r["arrivals"] == "burst" else T["arr_steady"].format(l=r["load_pct"]), tol=r["tol"]))
    if out["keep"]:
        # say why: no gain at all (no queue), or a gain that only comes by breaking the fairness limit
        over = res[(res.predictor == "pred_ml") & (res.rule != "FCFS") & ~res.ok]
        top = over.faster.max() if len(over) else 0
        st.info(T["keep_fair"].format(pct=top) if top >= 0.02 else T["keep"])
    else:
        se = best.get("faster_se", 0)   # under 1%: one decimal, so a small error does not read as "± 0%"
        st.success(T["use"].format(how=T["how"][best.rule], pct=best.faster, se=f"{se:.1%}" if se < 0.01 else f"{se:.0%}"))
    u = unit_for(min(fcfs.mean_lat, best.mean_lat))   # one unit for the whole table, so the two columns compare at a glance
    cmp = pd.DataFrame({T["col_metric"]: [T["m_avg"], T["m_p90"], T["m_wait"], T["m_10s"]],
                        T["col_fcfs"]: [fmt_t(fcfs.mean_lat, u), fmt_t(fcfs.p90_lat, u), fmt_t(fcfs.max_wait, u), f"{fcfs.wait_under_10s:.0%}"],
                        T["col_best"]: [fmt_t(best.mean_lat, u), fmt_t(best.p90_lat, u), fmt_t(best.max_wait, u), f"{best.wait_under_10s:.0%}"]})
    if out.get("finish_all_min") is not None: cmp = cmp.iloc[:3]   # all at once: almost nobody starts within 10 s, so the row says nothing
    st.dataframe(cmp, hide_index=True)
    # two short lines: how far the numbers were checked against real data (asked for in the proposal feedback), and what predicting costs
    run = st.session_state.sched_run
    code_share = sum(x["share"] for x in run["mix"] if x["task"] == "sourcegraph-fim")
    optimistic = code_share > 0 or run["model"].startswith("meta-llama") or any(k in run["model"] for k in ("480B", "405B"))
    mixed = sum(1 for x in run["mix"] if x["share"] > 0) > 1
    trust = [T["tr_burst"] if run["arrivals"] == "burst" else T["tr_steady"]] + ([T["tr_mix"]] if mixed else []) + ([T["tr_opt"]] if optimistic else [])
    st.caption(" · ".join(trust) + ".")
    sp = api_get("predictor", "/speed", soft=True)   # the predictor owns its own timing; without it the page just skips this line
    if sp:
        saved = fcfs.mean_lat - best.mean_lat
        st.caption((T["cost_keep"] if out["keep"] or saved <= 0 else T["cost"]).format(med=sp["median_ms"], saved=saved))

    st.subheader(T["gain"], help=T["gain_help"])
    # today's arrival order next to every rule with our prediction, in real time: how long a request takes on average to finish
    plot = res[(res.rule == "FCFS") | ((res.predictor == "pred_ml") & res.rule.isin(RULE_KEYS))].copy()
    flat = plot[plot.rule != "FCFS"].faster.abs().max() < 0.01   # no queue: every rule within 1% of arrival order, nothing to compare
    if flat: st.info(T["flat"])
    else: st.caption(T["gain_cap"].format(a=fmt_t(limit_s)))
    rec_rule = None if out["keep"] else best.rule
    plot["Option"] = [T["base_lab"] if r == "FCFS" else T["rules"][r] for r in plot.rule]
    plot["kind"] = ["base" if r == "FCFS" else "rec" if r == rec_rule else "ok" if ok else "over" for r, ok in zip(plot.rule, plot.ok)]
    cu = unit_for(plot.mean_lat.min())   # one unit for the whole chart
    plot["val"] = plot.mean_lat / {"s": 1, "min": 60, "h": 3600}[cu]
    plot["label"] = [fmt_t(v, cu) + {"rec": "  ★", "over": "  ⚠"}.get(k, "") for v, k in zip(plot.mean_lat, plot.kind)]
    plot["avg"] = [fmt_t(v, cu) for v in plot.mean_lat]; plot["wait"] = [fmt_t(w) for w in plot.max_wait]
    order = [T["base_lab"]] + [T["rules"][r] for r in RULE_KEYS]
    y = alt.Y("Option:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13, labelLimit=280))
    bars = alt.Chart(plot).mark_bar(height={"band": 0.7}, cornerRadiusEnd=4).encode(
        x=alt.X("val:Q", title=T["x_axis"].format(u=cu), axis=alt.Axis(labelAngle=0, grid=True, tickCount=6), scale=alt.Scale(domain=[0, plot.val.max() * 1.25])),
        y=y, color=alt.Color("kind:N", scale=alt.Scale(domain=["base", "rec", "ok", "over"], range=["#8f8d87", "#1c4f8f", "#2a78d6", "#b9d3f2"]), legend=None),
        tooltip=[alt.Tooltip("Option:N", title=" "), alt.Tooltip("avg:N", title=T["m_avg"]), alt.Tooltip("wait:N", title=T["m_wait"])])
    labels = alt.Chart(plot).mark_text(align="left", dx=4, fontSize=13, color="#52514e").encode(x="val:Q", y=y, text="label:N")
    if not flat: st.altair_chart((bars + labels).properties(height=52 * len(order)), width="stretch")

    def option_table(d, rec=None):
        # one row per option, fastest first; the recommended row is tinted, rows over the fairness limit are greyed out
        d = d.sort_values("mean_lat").copy()
        d["faster"] = d.faster.where(d.faster.abs() >= 0.005, 0.0)   # differences under 0.5% show as 0%, not "-0%"
        d["option"] = [T["rules"]["FCFS"] if r == "FCFS" else f"{T['short'][p]} + {T['rules'][r]}" for p, r in zip(d.predictor, d.rule)]
        d["status"] = [T["st_base"] if r == "FCFS" else T["st_rec"] if (p, r) == rec else T["st_ok"] if ok else T["st_over"]
                       for p, r, ok in zip(d.predictor, d.rule, d.ok)]
        keys = ["option", "status", "mean_lat", "faster", "max_wait", "wait_rel", "wait_under_10s"]
        rec_row, ok_rows = (d.predictor + d.rule == "".join(rec)).values if rec else np.zeros(len(d), bool), d.ok.values
        out = d[keys].rename(columns=T["cols"]).reset_index(drop=True)
        def style(row):
            i = row.name
            if rec_row[i]: return ["background-color: rgba(42, 120, 214, 0.28); font-weight: 700"] * len(row)   # translucent: readable in light and dark theme
            if not ok_rows[i]: return ["color: #8f8d87"] * len(row)
            return [""] * len(row)
        c = T["cols"]
        return out.style.apply(style, axis=1).format({c["mean_lat"]: "{:.0f}", c["faster"]: "{:+.0%}", c["max_wait"]: "{:.0f}",
                                                      c["wait_rel"]: "{:.1f}x", c["wait_under_10s"]: "{:.0%}"})

    with st.expander(T["all_nums"]):
        rec = None if best.rule == "FCFS" else ("pred_ml", best.rule)
        st.markdown(f"**{T['t_usable']}**"); st.caption(T["t_usable_cap"].format(a=fmt_t(limit_s)))
        st.dataframe(option_table(res[(res.rule == "FCFS") | (res.predictor == "pred_ml")], rec), hide_index=True, width="stretch")
        st.markdown(f"**{T['t_ref']}**"); st.caption(T["t_ref_cap"])
        st.dataframe(option_table(res[res.predictor.isin(["pred_lookup", "output_len"])]), hide_index=True, width="stretch")
        st.caption(T["foot"].format(b=out["B"], ms=step_s * 1000, n=N, s=SEEDS))

evidence.scheduling()   # the evidence behind the advisor: when reordering helps, measured over many settings
