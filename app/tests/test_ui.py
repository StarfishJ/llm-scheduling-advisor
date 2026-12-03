# UI tests: drive the Streamlit app in headless Chrome and click through the options of every page (run with all services up):
#   .venv/bin/python -I app/tests/test_ui.py [screenshot_dir]
import re, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

APP = "http://localhost:8501"
EXAMPLES_REASON = ("What is the correct answer to the following question: A particle of mass m moves in a one-dimensional potential "
                   "V(x) = k x^4. How does the energy of the n-th level scale with n for large n?\n\nChoices:\n(A) n^(4/3)\n(B) n^2\n(C) n^(2/3)\n(D) n")
SHOTS = Path(sys.argv[1]) if len(sys.argv) > 1 else None
ERR = ["Traceback", "KeyError", "TypeError", "ValueError", "service answered", "Cannot reach", "StreamlitAPIException", "DeltaGenerator"]
FAIL, N = [], 0


def check(cond, what):
    global N
    N += 1
    if not cond: FAIL.append(what); print("  FAIL:", what, flush=True)


def settle(pg, extra=600):
    """Wait until Streamlit has finished rerunning (no running indicator), then a little more for charts."""
    pg.wait_for_timeout(400)
    try: pg.wait_for_function("() => !document.querySelector('[data-testid=stStatusWidget]')", timeout=90000)
    except Exception: pass
    pg.wait_for_timeout(extra)


def page_text(pg):
    """Visible text plus the cells of every table (Streamlit draws tables on a canvas, so they are not in innerText)."""
    cells = pg.locator("[data-testid=stDataFrame] [role=gridcell], [data-testid=stDataFrame] [role=columnheader]")
    return pg.inner_text("body") + "\n" + "\n".join(cells.all_inner_texts())


def ok(pg, what, must=()):
    t = page_text(pg); errs = [e for e in ERR if e in t]
    check(not errs, f"{what}: error text {errs}")
    for m in must: check(m in t, f"{what}: expected '{m}'")
    if SHOTS: pg.screenshot(path=str(SHOTS / (re.sub(r"\W+", "_", what)[:60] + ".png")), full_page=True)


def seg(pg, label):   # a segmented-control / pill option
    pg.locator("button", has_text=re.compile(rf"^\s*{re.escape(label)}\s*$")).first.click(); settle(pg)


def select(pg, box, text):   # a selectbox: open it, type, Enter
    box.click(); pg.wait_for_timeout(300); pg.keyboard.type(text); pg.wait_for_timeout(300); pg.keyboard.press("Enter"); settle(pg)


def slider(pg, i, key, where=None):   # press Home / End on the i-th slider
    s = (where or pg).get_by_role("slider").nth(i); s.focus(); pg.keyboard.press(key); pg.wait_for_timeout(300)


def run(pg):
    pg.get_by_role("button", name=re.compile("Run simulation|开始模拟")).click()
    pg.wait_for_timeout(800)
    pg.wait_for_function("() => !document.body.innerText.includes('Simulating every option') && !document.body.innerText.includes('正在用真实请求模拟')", timeout=120000)
    settle(pg)


T0 = time.time()
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)

    # ---------------- page 1: analyze a prompt ----------------
    print("prompt page", flush=True)
    pg = b.new_page(viewport={"width": 1300, "height": 1000})
    # ---------------- start page: the app opens on the prompt page ----------------
    pg.goto(APP); settle(pg, 2500)
    ok(pg, "start page is the prompt page", ["How long will the answer be?", "Scheduling advisor"])
    check(pg.get_by_role("link", name="Overview").count() == 0, "no Overview page in the navigation")
    pg.get_by_role("link", name="Scheduling advisor").first.click(); settle(pg, 1500)
    check("Should you reorder requests?" in pg.inner_text("body"), "navigation opens the advisor")
    pg.goto(APP + "/"); settle(pg, 2500)
    for ex in ["Short question", "Long explanation", "Coding question", "Reasoning question"]:
        pg.get_by_role("button", name=ex).click(); settle(pg, 1500)
        ok(pg, f"prompt example {ex}", ["Predicted answer length", "How accurate is the prediction?", "Predicted in"])
    pg.get_by_role("button", name="Coding question").click(); settle(pg, 1500)
    ok(pg, "prompt LMArena coding example", ["real answer on LMArena", "This prompt is in the public LMArena dataset"])
    check("Details" not in pg.inner_text("body") and " Wh" not in pg.inner_text("body"), "prompt: no details table, no time or energy")
    picker = lambda: pg.locator("[data-testid=stMultiSelect]").first.inner_text()
    # the request type is detected from the prompt (no picker), and only that type's models are offered
    pg.get_by_role("button", name="Reasoning question").click(); settle(pg, 1500)
    check("Reasoning (thinking on), detected from the prompt" in pg.inner_text("body"), "prompt reasoning example: detected as reasoning")
    check("gpt-oss-120b" in picker() and "Llama-3.1-8B-Instruct" not in picker(), f"prompt reasoning: only models with reasoning data ({picker()!r})")
    ok(pg, "prompt reasoning example predicted", ["Predicted answer length"])
    pg.get_by_role("button", name="Editor code completion").click(); settle(pg, 1500)
    check("Code completion, detected from the prompt" in pg.inner_text("body"), "prompt editor example: detected as code completion")
    check("Qwen3-Coder" in picker() and "Llama" not in picker(), "prompt code completion: only code models")
    ok(pg, "prompt code completion", ["Predicted answer length"])
    box_ = pg.locator("textarea")
    for text, label in [("Explain recursion.", "Chat (thinking off)"), ("def quicksort(a):\n    # finish this function\n", "Chat (thinking off)"),
                        (EXAMPLES_REASON, "Reasoning (thinking on)")]:
        box_.fill(text); pg.locator("h1").first.click(); settle(pg, 1500)
        check(f"{label}, detected from the prompt" in pg.inner_text("body") and "Predicted answer length" in pg.inner_text("body"),
              f"prompt {text[:20]!r}: detected as {label} and predicted")
    check(pg.locator("button", has_text=re.compile(r"^\s*Reasoning \(thinking on\)\s*$")).count() == 0, "prompt: no request-type picker")
    box = pg.locator("textarea")
    for name, text in [("chinese", "请详细解释一下量子计算的基本原理，并举例说明。"), ("long", "Summarize this. " + "All work and no play makes Jack a dull boy. " * 400),
                       ("code", "def quicksort(a):\n    # finish this function\n"), ("one word", "Hi")]:
        box.fill(text); pg.locator("h1").first.click(); settle(pg, 1500)
        ok(pg, f"prompt input {name}", ["Predicted answer length"])
    box.fill("    "); pg.locator("h1").first.click(); settle(pg)
    ok(pg, "prompt whitespace only", ["Type a prompt above"])
    box.fill("Explain recursion."); pg.locator("h1").first.click(); settle(pg, 1000)
    ms_input = pg.locator("[data-testid=stMultiSelect] input").first
    ms_input.click(); pg.keyboard.type("Qwen3-Coder"); pg.wait_for_timeout(500)
    offered = pg.locator("[role=option]").all_inner_texts()
    check(not any("Coder" in o for o in offered), f"prompt chat: code-only models are not offered ({offered})"); pg.keyboard.press("Escape"); settle(pg, 500)
    for m in ["gemma-3-12b-it", "gemma-3-27b-it", "Llama-3.3-70B-Instruct", "Llama-3.1-70B-Instruct"]:   # 3 chat defaults + 4 tries -> capped at 6
        ms_input.click(); pg.keyboard.type(m); pg.wait_for_timeout(500); pg.keyboard.press("Enter"); pg.keyboard.press("Escape"); settle(pg, 1500)
    ok(pg, "prompt six models", ["Predicted answer length", "gemma-3-12b-it", "Llama-3.3-70B-Instruct"])
    n_tags = pg.locator("[data-testid=stMultiSelect] [data-tag-index]").count()
    check(n_tags == 6, f"prompt: 6 models selected with the cap at 6 (got {n_tags})")
    check("Llama-3.1-70B-Instruct" not in page_text(pg).split("Check with a real LLM")[0], "prompt: a 7th model is not accepted")
    pg.locator("[data-testid=stMultiSelect] [aria-label*='Clear all'], [data-testid=stMultiSelect] svg[title*='Clear all']").first.click(); settle(pg)
    ok(pg, "prompt no models", ["Pick at least one model"])
    box.fill("What might methane-based life look like, and how might abiogenesis work at the temperature ranges needed for liquid methane?"); pg.locator("h1").first.click(); settle(pg, 1500)
    ms = pg.locator("[data-testid=stMultiSelect] input").first; ms.click(); pg.keyboard.type("gemma-3-27b-it"); pg.wait_for_timeout(500)
    pg.keyboard.press("Enter"); pg.keyboard.press("Escape"); settle(pg, 1500)
    ok(pg, "prompt LMArena prompt shows the real answer", ["real answer on LMArena", "This prompt is in the public LMArena dataset"])

    # ---------------- page 2: scheduling advisor ----------------
    print("scheduler page", flush=True)
    pg.goto(APP + "/scheduler_page"); settle(pg, 1500); run(pg) if "Recommendation" not in pg.inner_text("body") else None
    check("with this limit, at most" in pg.locator("[data-testid=stSidebar]").inner_text(), "scheduler: fairness limit shown in seconds")
    ok(pg, "scheduler default (all at once)", ["Recommendation", "Average time to finish, by ordering rule", "Arrival order (today)", "Predicting takes about",
                                                "checked against real measurements",
                                                "batch of 1,024 requests", "to finish all of them"])
    side = pg.locator("[data-testid=stSidebar]")
    check("Arrival rate" not in side.inner_text(), "scheduler: server load hidden by default (all at once)")
    side.get_by_text("One by one", exact=True).click(); settle(pg)
    check("Arrival rate" in side.inner_text() and "Settings changed" in pg.inner_text("body"), "scheduler: server load shown for steady, stale warning")
    run(pg); ok(pg, "scheduler steady", ["Recommendation", "simulated (random arrival times), not checked against real data", "Requests arrive at random times", "one by one at"])
    check("Requests in the batch" not in side.inner_text(), "scheduler: batch size hidden for steady")
    for name, act in [("share 0%", lambda: slider(pg, 0, "Home", side)), ("share 100%", lambda: slider(pg, 0, "End", side)),
                      ("load 50%", lambda: slider(pg, 1, "Home", side)), ("load 99%", lambda: slider(pg, 1, "End", side)),
                      ("fairness 1.0x", lambda: slider(pg, 2, "Home", side)), ("fairness 3.0x", lambda: slider(pg, 2, "End", side)),
                      ("all at once", lambda: side.get_by_text("All at once", exact=True).click())]:
        act(); run(pg); ok(pg, f"scheduler {name}", ["Recommendation", "Average time to finish, by ordering rule", "Predicting takes about"] + (["checked against real measurements"] if name == "all at once" else []))
        check("Settings changed" not in pg.inner_text("body"), f"scheduler {name}: no stale-settings warning after Run")
    check("Arrival rate" not in side.inner_text(), "scheduler: server load hidden again for all at once")
    pg.get_by_text("Numbers for every option").click(); settle(pg)
    ok(pg, "scheduler all numbers", ["Options you can use", "For reference only"])
    for name, must in [("Busy live service", "concurrency limit 16 ·"), ("Quiet live service", "one by one at 60%"), ("Overnight batch job", "batch of 2,048 requests")]:
        pg.get_by_role("button", name=name).click(); pg.wait_for_timeout(800)
        pg.wait_for_function("() => !document.body.innerText.includes('Simulating every option')", timeout=120000); settle(pg)
        ok(pg, f"scheduler preset {name}", ["Recommendation", must]); check("Settings changed" not in pg.inner_text("body"), f"scheduler preset {name}: runs right away")
    sel = side.locator("[data-testid=stSelectbox]")
    for m, must in [("Qwen3-Coder-30B-A3B-Instruct", "only has"), ("gpt-oss-20b", "only has"), ("DeepSeek-V3.1", "share"), ("Llama-3.1-8B-Instruct", "only has")]:
        select(pg, sel.nth(0), m)
        check("Settings changed" in pg.inner_text("body"), f"scheduler model {m}: warns before Run")
        run(pg); ok(pg, f"scheduler model {m}", ["Recommendation", must] + (["too optimistic"] if m.startswith("Llama") or "Coder" in m else []))
    check(sel.count() == 3, "scheduler: model, GPUs and concurrency limit are separate options")
    select(pg, sel.nth(2), "8"); run(pg); ok(pg, "scheduler 8 requests at once", ["Recommendation"])
    check(sel.nth(2).locator("input").input_value() == "8", f"scheduler: concurrency limit set to 8 ({sel.nth(2).locator("input").input_value()!r})")

    # ---------------- evidence: bottom of the prompt page (prediction) and of the advisor (scheduling) ----------------
    print("evidence sections", flush=True)
    pg.goto(APP + "/"); settle(pg, 2500)
    check(pg.get_by_role("link", name="Explore").count() == 0, "no Explore page in the navigation")
    check("中文" not in pg.inner_text("body"), "no language switch")
    ok(pg, "evidence on empty prompt page", ["Type a prompt above", "How accurate is the prediction?", "Our model (LightGBM)"])
    pg.get_by_role("button", name="Short question").click(); settle(pg, 1500)
    ok(pg, "evidence below a prediction", ["Predicted answer length", "How accurate is the prediction?"])
    pg.get_by_text("By request type", exact=True).click(); settle(pg)
    ok(pg, "evidence by request type", ["Reasoning answers vary most"])
    pg.get_by_text("All the models we tried").click(); settle(pg)
    ok(pg, "evidence all models", ["LightGBM (TF-IDF)", "Stacking (7 models)"])
    seg(pg, "Average error (log scale, lower is better)"); ok(pg, "evidence accuracy log-MAE", ["0.754"])
    pg.get_by_text("Can it spot the long requests?").click(); settle(pg)
    for top in ["50%", "10%", "25%"]:
        seg(pg, top); ok(pg, f"evidence long top {top}", ["Telling long from short", "ROC curve", "What your setting does"])
    for method in ["Separate long/short model", "Predicted length (used by the app)"]:
        seg(pg, method); ok(pg, f"evidence long {method[:20]}", ["Telling long from short"])
    for key in ["Home", "End"]:
        slider(pg, 0, key); settle(pg, 1000); ok(pg, f"evidence long ratio {key}", ["Average cost per request"])
    pg.goto(APP + "/scheduler_page"); settle(pg, 2500)
    pg.wait_for_function("() => !document.body.innerText.includes('Simulating every option')", timeout=120000); settle(pg)
    ok(pg, "evidence on the advisor", ["Does a better prediction mean faster scheduling?"])
    check("When does reordering help?" not in pg.inner_text("body"), "advisor: no heatmap any more")
    pg.get_by_text("Does a better prediction mean faster scheduling?").click(); settle(pg)
    ok(pg, "evidence curve", ["Only up to a point", "True length + noise"])
    b.close()

print(f"\n{N - len(FAIL)}/{N} checks passed in {time.time() - T0:.0f}s")
sys.exit(1 if FAIL else 0)
