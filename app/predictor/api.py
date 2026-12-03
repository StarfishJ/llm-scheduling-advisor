# Handlers for predictor/openapi.yaml (Connexion maps each operationId to a function here). Owner: Yuchen Huang.
import core


def health():
    try:
        core.predict("Hello", [core.DEFAULT_MODELS[0]])
    except Exception as e:
        return {"message": f"Predictor service is unhealthy: {e}"}, 500
    return {"message": "Predictor service is OK"}


def list_models():
    return dict(models=[dict(id=m, name=core.short(m), tasks=core.tasks_of(m), typed=core.can_predict(m)) for m in core.models()],
                default_models=[m for m in core.DEFAULT_MODELS if core.can_predict(m)])


def predict(body):
    text, llms, task = body["text"], list(dict.fromkeys(body["models"])), body.get("task")
    if not text.strip(): return {"detail": "empty prompt"}, 400
    bad = [m for m in llms if m not in core.models()]
    if bad: return {"detail": f"unknown models: {bad}"}, 400
    no_tok = [m for m in llms if not core.can_predict(m)]
    if no_tok: return {"detail": f"no tokenizer for {no_tok}, so their prompt length cannot be counted"}, 400
    return core.predict(text, llms, task)


def speed():
    return core.speed()


def replay(model):
    if model not in core.models(): return {"detail": f"unknown model {model}"}, 404
    return core.replay(model)


def lengths():
    return core.lengths()


def accuracy():
    return core.accuracy()


def long_requests(top=25, ratio=5.0, method="regression"):
    return core.long_requests(int(top), float(ratio), method)



def live_models():
    import live
    return live.providers()


def run_live(body):
    import live
    text, prov, m, task = body["text"], body["provider"], body["model"], body.get("task", "lm-arena-chat")
    if not text.strip(): return {"detail": "empty prompt"}, 400
    if prov not in live.PROVIDERS: return {"detail": f"unknown provider {prov}"}, 400
    if not live.PROVIDERS[prov]["ready"](): return {"detail": f"{live.PROVIDERS[prov]['name']} is not set up: {live.PROVIDERS[prov]['setup']}"}, 400
    runs = int(body.get("runs", 1))
    if runs not in (1, 3): return {"detail": "runs must be 1 or 3"}, 400
    try:
        return live.run(prov, m, text, task, body.get("seed"), runs)
    except Exception as e:
        return {"detail": f"{live.PROVIDERS[prov]['name']} failed for {m}: {type(e).__name__}: {str(e)[:300]}"}, 503
