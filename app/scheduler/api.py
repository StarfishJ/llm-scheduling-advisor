# Handlers for scheduler/openapi.yaml (Connexion maps each operationId to a function here). Owner: Wenxuan Yang.
import functools
import core

UNAVAILABLE = 503


@functools.lru_cache(maxsize=1)
def _self_check():
    """One real simulation, run once: it proves the data load and the predictor answers. A success is remembered (later health checks
    answer at once, even on a slow CPU); a failure raises, so it is not remembered and the next check tries again."""
    m = core.models()[0]; opts, i = core.gpu_options(m); o = opts[i]
    core.advise(m, o["gpu"], o["n"], o["b"], ((core.model_tasks(m)[0], 100),), "burst", 1.5)
    return True


def health():
    try:
        _self_check()
    except core.PredictorUnavailable as e:
        return {"message": f"Scheduler service is up, but {e}"}, UNAVAILABLE
    except Exception as e:
        return {"message": f"Scheduler service is unhealthy: {e}"}, 500
    return {"message": "Scheduler service is OK"}


def list_models():
    return dict(models=[dict(id=m, name=core.short(m)) for m in core.models()])


def model_setup(model):
    if model not in core.models(): return {"detail": f"unknown model {model}"}, 404
    gpus, default = core.gpu_options(model)
    try:
        tasks = core.model_tasks(model)
    except core.PredictorUnavailable as e:
        return {"detail": str(e)}, UNAVAILABLE
    share = core.replay(model).task.value_counts(normalize=True).round(4).to_dict()   # each request type's share in the measurements
    return dict(gpus=gpus, default=default, tasks=tasks, data_share=share)


def hardware():
    return core.hardware()


def estimate(body):
    items = body["items"]
    bad = [x["model"] for x in items if x["model"] not in core.request_times()]
    if bad: return {"detail": f"no measured requests for {bad}"}, 400
    if any(not (x["tokens"] > 0) for x in items): return {"detail": "tokens must be > 0"}, 400
    return [core.estimate(x["model"], float(x["tokens"])) for x in items]


def _untrained(model, body, tasks):
    """A request type in the traffic that this model has no data for (it was never trained or measured on it): refuse, never drop it."""
    bad = sorted({m["task"] for m in body["mix"] if m["share"] > 0 and m["task"] not in tasks})
    if bad: return {"detail": f"{core.short(model)} has no data for request type(s) {bad}; its types are {tasks}"}, 400


def capacity(body):
    model = body["model"]
    if model not in core.models(): return {"detail": f"unknown model {model}"}, 400
    try:
        tasks = core.model_tasks(model)
        if (err := _untrained(model, body, tasks)): return err
        mix = tuple((m["task"], m["share"]) for m in body["mix"] if m["task"] in tasks and m["share"] > 0)
        if not mix: return {"detail": f"traffic shares must be > 0 for at least one of: {tasks}"}, 400
        return core.capacity(model, body["gpu"], body["n_gpus"], body["slots"], mix)
    except core.NotMeasured as e:
        return {"detail": str(e)}, 400
    except core.PredictorUnavailable as e:
        return {"detail": str(e)}, UNAVAILABLE


def simulate(body):
    model = body["model"]
    if model not in core.models(): return {"detail": f"unknown model {model}"}, 400
    gpus, _ = core.gpu_options(model)
    if not any(g["gpu"] == body["gpu"] and g["n"] == body["n_gpus"] and g["b"] == body["slots"] for g in gpus):
        return {"detail": "this GPU setup was not measured for this model; see /api/setup"}, 400
    try:
        tasks = core.model_tasks(model)
        if (err := _untrained(model, body, tasks)): return err
        mix = tuple((m["task"], m["share"]) for m in body["mix"] if m["task"] in tasks and m["share"] > 0)
        if not mix: return {"detail": f"traffic shares must be > 0 for at least one of this model's request types: {tasks}"}, 400
        load = "burst" if body.get("arrivals", "steady") == "burst" else body.get("load_pct", 95) / 100
        batch = int(body.get("batch", 1000)) if load == "burst" else None   # all at once: how many requests are sent together
        return core.advise(model, body["gpu"], body["n_gpus"], body["slots"], mix, load, float(body.get("tol", 1.5)), batch)
    except core.NotMeasured as e:
        return {"detail": str(e)}, 400
    except core.PredictorUnavailable as e:
        return {"detail": str(e)}, UNAVAILABLE


def matrix():
    return core.matrix()


def curve():
    return core.curve()
