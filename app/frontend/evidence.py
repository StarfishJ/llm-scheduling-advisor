# The evidence behind the two pages, shown at the bottom of each (this replaced the separate Explore page).
#   prediction():  on the prompt page  - how accurate the length prediction is (predictor /accuracy, /long-requests)
#   scheduling():  on the advisor page - whether a better prediction would schedule much better (scheduler /curve)
# Layout of every section: a question as the heading, the answer in one sentence, the chart, and the method in a collapsed box.
import pandas as pd, streamlit as st, altair as alt
from common import api_get

BLUE, DARK_BLUE, GRAY, LIGHT, ORANGE = "#2a78d6", "#1c4f8f", "#8f8d87", "#cfcdc6", "#eb6834"
RATIOS = [0.5, 1, 2, 3, 5, 7, 10, 15, 20]
SIMPLE = ["Baseline: global mean", "Baseline: per-model median"]
T = dict(
    tasks={"lm-arena-chat": "Chat", "gpqa": "Reasoning", "sourcegraph-fim": "Code"}, req_type="Request type",
    # how good is the prediction (prompt page)
    ac_head="How accurate is the prediction?",
    ac_take="On prompts it has never seen, **{ml:.0%}** of our predictions are within 2x of the real length, against **{base:.0%}** for the best "
            "simple rule. That is enough to get most of the scheduling gain.",
    ac_x="Predictions within 2x of the real length",
    ac_names={"Baseline: global mean": "Always guess the average", "Baseline: per-model median": "Each model's typical length", "chosen": "Our model (LightGBM)"},
    task_head="By request type",
    task_note="Reasoning answers vary most with the question, so reading the prompt helps most there. Code completions are short and "
              "depend mostly on the model.",
    # all models (collapsed)
    cmp_head="All the models we tried", cmp_metric="Score",
    metrics={"within2x": "Within 2x of the real length", "log_mae": "Average error (log scale, lower is better)"},
    cmp_cap="Average of {n} train/test splits (80/20, split by prompt, stratified by request type). Settings chosen by grid search with 5-fold "
            "cross-validation inside each training part.",
    fam={"baseline": "Simple rule", "ml": "Single model", "ensemble": "Combination of models", "chosen": "Our choice"},
    names={"Baseline: global mean": "Always the average", "Baseline: per-model median": "Each model's typical length",
           "Ridge (TF-IDF)": "Ridge (TF-IDF)", "LightGBM (TF-IDF)": "LightGBM (TF-IDF)", "ExtraTrees": "ExtraTrees (TF-IDF)",
           "kNN (TF-IDF)": "Nearest neighbors (TF-IDF)", "Ridge (emb)": "Ridge (embeddings)", "LightGBM (emb)": "LightGBM (embeddings)",
           "kNN (emb)": "Nearest neighbors (embeddings)", "Ensemble: weighted": "Weighted average (7 models)", "Ensemble: stacking": "Stacking (7 models)"},
    cols=dict(name="Model", fam="Type", within2x="Within 2x", log_mae="Avg. error (log)", times="Typically off by"),
    cmp_take="The top four are within 0.02 of each other. We use LightGBM because it is one small, fast model (stacking needs eight, ExtraTrees is 45x larger).",
    # long requests (collapsed)
    lr_head="Can it spot the long requests?",
    lr_intro="Here a request counts as **long** if it is among the longest answers of its model. A **missed** long request runs early and holds up "
             "everyone behind it; a **false alarm** makes a short request wait for nothing.",
    lr_top="Long means the longest", lr_tops={50: "50%", 25: "25%", 10: "10%"},
    lr_ratio="A missed long request is as bad as how many false alarms?",
    lr_method="Method", lr_methods={"regression": "Predicted length (used by the app)", "classifier": "Separate long/short model"},
    lr_auc="Telling long from short", lr_auc_help="0.5 = guessing, 1 = perfect. The 'typical length' rule scores 0.5: it gives every request of a model the same number.",
    lr_plain="Caught at the model's own cutoff", lr_plain_help="Flag a request as long when its predicted length is above that model's cutoff for 'long'.",
    lr_plain_clf="Caught at 50% probability", lr_plain_clf_help="Flag a request as long when the separate model says it is more likely long than not.",
    lr_caught="Caught with your setting", lr_fa="false alarms {v:.0%}",
    lr_cost="Average cost per request", lr_cost_d="{d:+.0%} vs. no model", lr_cost_help="Missed long requests x your setting + false alarms, per request. "
            "'No model' = flag every request or none, whichever is cheaper.",
    roc_head="Caught vs. false alarms (ROC curve)", roc_x="False alarms (share of short requests flagged)", roc_y="Long requests caught",
    cm_head="With your setting", cm_rows=["Actually long", "Actually short"], cm_cols=["Flagged long", "Flagged short"],
    cm_note="The line is at {line:.0%} of the cutoff: predictions run low for long answers, so the line has to come down to catch them.",
    lr_clf_line="The separate model's threshold is a probability, not a line on the predicted length.",
    sw_head="What your setting does", sw_x="How much worse a missed long request is than a false alarm", sw_y="Share of requests",
    sw_caught="Long requests caught", sw_fa="Short requests flagged",
    lr_cmp="Telling long from short (AUC): predicted length **{r:.3f}**, separate long/short model **{c:.3f}**. The separate model ranks a little better, "
           "but it gives no length (needed for time, energy and the scheduling rules), so the app keeps the length model.",
    lr_note="Every request is judged by a model that never saw its prompt, and the threshold is chosen on other requests.",
    # does a better prediction mean faster scheduling (advisor page, collapsed)
    cv_head="Does a better prediction mean faster scheduling?",
    cv_take="Only up to a point. Our model already gets requests done in **{ml:.0%}** of the arrival-order time; knowing every length exactly gives **{orc:.0%}**.",
    cv_x="How well the estimate orders requests (1 = perfect order)", cv_y="Time vs. arrival order (lower is better)",
    cv_noise="True length + noise", cv_lookup="Lookup by request type", cv_ml="Our model", cv_kind="Estimate",
    cv_details="Qwen3-32B, concurrency 16, 97% busy, shortest first, average of 8 runs. Gray line: the true length with random error added, "
               "from a lot of error (left) to none (right). The x-axis is the rank correlation with the true length. The lookup does better "
               "than its score suggests because it separates long reasoning answers from short chat answers.")


# ---------------- prompt page ----------------
def prediction():
    st.subheader(T["ac_head"])
    A = api_get("predictor", "/accuracy", soft=True)
    if A:
        ov = pd.DataFrame(A["overall"]).set_index("model")
        st.markdown(T["ac_take"].format(ml=ov.loc[A["chosen"], "within2x"], base=ov.loc[SIMPLE, "within2x"].max()))
        # the chosen model against the two simple rules
        s3 = pd.DataFrame({"name": [T["ac_names"][m] for m in SIMPLE] + [T["ac_names"]["chosen"]],
                           "within2x": [ov.loc[m, "within2x"] for m in SIMPLE] + [ov.loc[A["chosen"], "within2x"]], "ours": [False, False, True]})
        y = alt.Y("name:N", sort=s3.name.tolist(), title=None, axis=alt.Axis(labelLimit=320, labelFontSize=13))
        b0 = alt.Chart(s3).mark_bar(cornerRadiusEnd=4, height=22).encode(
            x=alt.X("within2x:Q", title=T["ac_x"], axis=alt.Axis(format=".0%", tickCount=5), scale=alt.Scale(domain=[0, 1])), y=y,
            color=alt.condition("datum.ours", alt.value(BLUE), alt.value(GRAY)), tooltip=[alt.Tooltip("name:N", title=" "), alt.Tooltip("within2x:Q", format=".0%")])
        t0 = alt.Chart(s3).mark_text(align="left", dx=4, fontSize=13, color="#52514e").encode(x="within2x:Q", y=y, text=alt.Text("within2x:Q", format=".0%"))
        st.altair_chart((b0 + t0).properties(height=140), width="stretch")
        with st.expander(T["task_head"]):
            bt = pd.DataFrame(A["by_task"]); bt = bt[bt.model.isin(["Baseline: per-model median", A["chosen"]])].copy()
            bt["name"] = [T["ac_names"]["chosen"] if m == A["chosen"] else T["ac_names"][m] for m in bt.model]; bt["task_l"] = bt.task.map(T["tasks"])
            order = [T["ac_names"]["Baseline: per-model median"], T["ac_names"]["chosen"]]
            enc = dict(y=alt.Y("task_l:N", title=None, axis=alt.Axis(labelFontSize=13)), yOffset=alt.YOffset("name:N", sort=order))
            b1 = alt.Chart(bt).mark_bar(cornerRadiusEnd=4, height={"band": 0.9}).encode(
                x=alt.X("within2x:Q", title=T["ac_x"], axis=alt.Axis(format=".0%", tickCount=5), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("name:N", sort=order, scale=alt.Scale(domain=order, range=[GRAY, BLUE]), legend=alt.Legend(title=None, orient="top", labelLimit=400)),
                tooltip=[alt.Tooltip("task_l:N", title=T["req_type"]), alt.Tooltip("name:N", title=" "), alt.Tooltip("within2x:Q", format=".0%")], **enc)
            t1 = alt.Chart(bt).mark_text(align="left", dx=4, fontSize=12, color="#52514e").encode(x="within2x:Q", text=alt.Text("within2x:Q", format=".0%"), **enc)
            st.altair_chart((b1 + t1).properties(height=230), width="stretch")
            st.caption(T["task_note"])
        with st.expander(T["cmp_head"]):
            all_models(A)
    with st.expander(T["lr_head"]):
        long_requests()


def all_models(A):
    metric = st.segmented_control(T["cmp_metric"], list(T["metrics"]), default="within2x", format_func=T["metrics"].get, key="cmp_metric") or "within2x"
    a2 = pd.DataFrame(A["overall"]); a2["name"] = a2.model.map(T["names"])
    a2["fam"] = ["chosen" if m == A["chosen"] else "baseline" if m.startswith("Baseline") else "ensemble" if m.startswith("Ensemble") else "ml" for m in a2.model]
    a2["fam_l"] = a2.fam.map(T["fam"])
    a2 = a2.sort_values(metric, ascending=metric == "log_mae")
    fmt = ".0%" if metric == "within2x" else ".3f"
    y = alt.Y("name:N", sort=a2.name.tolist(), title=None, axis=alt.Axis(labelLimit=320, labelFontSize=12))
    bars = alt.Chart(a2).mark_bar(cornerRadiusEnd=4, height=16).encode(
        x=alt.X(f"{metric}:Q", title=T["metrics"][metric], axis=alt.Axis(format=fmt, tickCount=6)), y=y,
        color=alt.Color("fam_l:N", scale=alt.Scale(domain=[T["fam"][k] for k in ["baseline", "ml", "ensemble", "chosen"]], range=[LIGHT, GRAY, "#5f5e5a", BLUE]),
                        legend=alt.Legend(title=None, orient="bottom", direction="horizontal")),
        tooltip=[alt.Tooltip("name:N", title=T["cols"]["name"]), alt.Tooltip(f"{metric}:Q", format=fmt, title=T["metrics"][metric])])
    vals = alt.Chart(a2).mark_text(align="left", dx=4, fontSize=12, color="#52514e").encode(x=f"{metric}:Q", y=y, text=alt.Text(f"{metric}:Q", format=fmt))
    st.altair_chart((bars + vals).properties(height=28 * len(a2) + 40), width="stretch")
    st.markdown(T["cmp_take"])
    st.dataframe(pd.DataFrame({T["cols"]["name"]: a2.name, T["cols"]["fam"]: a2.fam_l, T["cols"]["within2x"]: a2.within2x.map("{:.0%}".format),
                               T["cols"]["log_mae"]: [f"{m:.3f} ± {s:.3f}" for m, s in zip(a2.log_mae, a2.log_mae_sd)],
                               T["cols"]["times"]: (2.718281828 ** a2.log_mae).map("{:.1f}x".format)}), hide_index=True, width="stretch")
    st.caption(T["cmp_cap"].format(n=A["splits"]))


def long_requests():
    st.markdown(T["lr_intro"])
    a, b = st.columns([1, 2])
    top = a.segmented_control(T["lr_top"], [50, 25, 10], default=25, format_func=T["lr_tops"].get, key="lr_top") or 25
    ratio = b.select_slider(T["lr_ratio"], RATIOS, value=5, format_func=lambda r: f"{r:g} : 1", key="lr_ratio")
    method = st.segmented_control(T["lr_method"], list(T["lr_methods"]), default="regression", format_func=T["lr_methods"].get, key="lr_method") or "regression"
    R = api_get("predictor", "/long-requests", soft=True, top=top, ratio=ratio, method=method)
    if not R: return
    ch, pl = R["chosen"], R["plain"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(T["lr_auc"], f"{R['auc']:.2f}", help=T["lr_auc_help"])
    clf = R["method"] == "classifier"
    m2.metric(T["lr_plain_clf"] if clf else T["lr_plain"], f"{pl['recall']:.0%}", T["lr_fa"].format(v=pl["false_alarm"]), delta_color="off", delta_arrow="off",
              help=T["lr_plain_clf_help"] if clf else T["lr_plain_help"])
    m3.metric(T["lr_caught"], f"{ch['recall']:.0%}", T["lr_fa"].format(v=ch["false_alarm"]), delta_color="off", delta_arrow="off")
    d = ch["cost"] / R["baseline"]["cost"] - 1 if R["baseline"]["cost"] else 0
    m4.metric(T["lr_cost"], f"{ch['cost']:.2f}", T["lr_cost_d"].format(d=d), delta_color="inverse", help=T["lr_cost_help"])
    left, right = st.columns(2)
    with left:
        st.markdown(f"**{T['roc_head']}**")
        roc = pd.DataFrame(R["roc"])
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=LIGHT, strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
        curve = alt.Chart(roc).mark_line(color=BLUE, strokeWidth=2.5).encode(
            x=alt.X("fpr:Q", title=T["roc_x"], axis=alt.Axis(format=".0%")), y=alt.Y("tpr:Q", title=T["roc_y"], axis=alt.Axis(format=".0%")))
        dot = alt.Chart(pd.DataFrame([dict(fpr=ch["false_alarm"], tpr=ch["recall"])])).mark_point(filled=True, size=120, color=DARK_BLUE).encode(x="fpr:Q", y="tpr:Q")
        st.altair_chart((diag + curve + dot).properties(height=300), width="stretch")
    with right:
        st.markdown(f"**{T['cm_head']}**")
        cm = pd.DataFrame({" ": T["cm_rows"],
                           T["cm_cols"][0]: [f"{ch['tp']:,} ({ch['recall']:.0%})", f"{ch['fp']:,} ({ch['false_alarm']:.0%})"],
                           T["cm_cols"][1]: [f"{ch['fn']:,} ({1 - ch['recall']:.0%})", f"{ch['tn']:,} ({1 - ch['false_alarm']:.0%})"]})
        st.dataframe(cm, hide_index=True, width="stretch")
        st.caption(T["cm_note"].format(line=ch["line"]) if ch["line"] is not None else T["lr_clf_line"])
    st.markdown(f"**{T['sw_head']}**")
    sw = pd.DataFrame(R["sweep"]).melt(id_vars="ratio", value_vars=["recall", "false_alarm"], var_name="what", value_name="share")
    sw["what_l"] = sw.what.map({"recall": T["sw_caught"], "false_alarm": T["sw_fa"]}); sw["r"] = sw.ratio.map(lambda r: f"{r:g}:1")
    xs = alt.X("r:N", sort=[f"{r:g}:1" for r in RATIOS], title=T["sw_x"], axis=alt.Axis(labelAngle=0))
    lines = alt.Chart(sw).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2).encode(
        x=xs, y=alt.Y("share:Q", title=T["sw_y"], axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("what_l:N", scale=alt.Scale(domain=[T["sw_caught"], T["sw_fa"]], range=[BLUE, ORANGE]), legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("r:N"), alt.Tooltip("what_l:N", title=" "), alt.Tooltip("share:Q", format=".0%")])
    mark = alt.Chart(pd.DataFrame({"r": [f"{ratio:g}:1"]})).mark_rule(color=GRAY, strokeDash=[4, 3]).encode(x=alt.X("r:N", sort=[f"{r:g}:1" for r in RATIOS]))
    st.altair_chart((lines + mark).properties(height=280), width="stretch")
    if "classifier" in R["auc_by_method"]:
        st.caption(T["lr_cmp"].format(r=R["auc_by_method"]["regression"], c=R["auc_by_method"]["classifier"]))
    st.caption(T["lr_note"])


# ---------------- advisor page ----------------
def scheduling():
    with st.expander(T["cv_head"]):
        C = api_get("scheduler", "/curve", soft=True)
        if C:
            c = pd.DataFrame(C); c["kind_l"] = c.kind.map({"noise": T["cv_noise"], "pred_lookup": T["cv_lookup"], "pred_ml": T["cv_ml"]})
            noise = c[c.kind == "noise"].sort_values("rank_corr"); pts = c[c.kind != "noise"]
            st.markdown(T["cv_take"].format(ml=float(pts[pts.kind == "pred_ml"].lat_r.iloc[0]), orc=float(noise.lat_r.iloc[-1])))
            x = alt.X("rank_corr:Q", title=T["cv_x"], scale=alt.Scale(domain=[0.2, 1]), axis=alt.Axis(tickCount=8))
            yy = alt.Y("lat_r:Q", title=T["cv_y"], scale=alt.Scale(zero=False), axis=alt.Axis(format=".0%", tickCount=6))
            tip = [alt.Tooltip("kind_l:N", title=T["cv_kind"]), alt.Tooltip("rank_corr:Q", format=".2f", title=T["cv_x"]),
                   alt.Tooltip("lat_r:Q", format=".0%", title=T["cv_y"])]
            line = alt.Chart(noise).mark_line(color=GRAY, strokeWidth=2).encode(x=x, y=yy)
            nd = alt.Chart(noise).mark_point(filled=True, size=50, color=GRAY).encode(x=x, y=yy, tooltip=tip)
            col = alt.Color("kind_l:N", scale=alt.Scale(domain=[T["cv_lookup"], T["cv_ml"]], range=[DARK_BLUE, BLUE]), legend=None)
            pt = alt.Chart(pts).mark_point(filled=True, size=180, opacity=1, stroke="white", strokeWidth=2).encode(x=x, y=yy, color=col, tooltip=tip)
            lab = alt.Chart(pts).mark_text(dx=6, dy=-14, align="left", fontSize=13, fontWeight="bold", color="#52514e").encode(x=x, y=yy, text="kind_l:N")
            nlab = alt.Chart(noise.iloc[[0]]).mark_text(dy=-12, align="left", fontSize=12, color=GRAY).encode(x=x, y=yy, text="kind_l:N")
            st.altair_chart((line + nd + pt + lab + nlab).properties(height=360), width="stretch")
            st.caption(T["cv_details"])
