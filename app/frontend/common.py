# Shared by the pages: the clients for the two backend services.
# The front end holds no model or data; everything comes from the services over HTTP. Point it elsewhere with
# PREDICTOR_URL / SCHEDULER_URL (e.g. when the services run on other machines or in containers).
import os, json, requests, streamlit as st

SERVICES = {
    "predictor": os.environ.get("PREDICTOR_URL", "http://127.0.0.1:8001/api"),   # app/predictor/server.py (Yuchen Huang)
    "scheduler": os.environ.get("SCHEDULER_URL", "http://127.0.0.1:8002/api"),   # app/scheduler/server.py (Wenxuan Yang)
}


class ServiceError(Exception):
    pass


# On Streamlit Community Cloud only this front end is started, so it starts the two backend services itself, on this machine, the first
# time any page runs (locally, app/run_all.sh has already started them and nothing happens). Skipped when PREDICTOR_URL / SCHEDULER_URL
# point elsewhere (services on other machines or in containers).
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
LOCAL = {"predictor": 8001, "scheduler": 8002}   # start the predictor first: the scheduler reads its replay set


def _up(service):
    try: return requests.get(SERVICES[service] + "/health", timeout=2).ok
    except requests.RequestException: return False


@st.cache_resource(show_spinner="Starting the prediction and scheduling services (about half a minute, only the first time)...")
def ensure_backends():
    import subprocess, sys, time
    started = {}
    for svc, port in LOCAL.items():
        if f"{svc.upper()}_URL" in os.environ or _up(svc): continue
        env = dict(os.environ, HOST="127.0.0.1", PORT=str(port))   # each service its own port, whatever PORT the platform set
        started[svc] = subprocess.Popen([sys.executable, str(ROOT / "app" / svc / "server.py")], cwd=str(ROOT), env=env)
        for _ in range(120):   # wait until it answers (loading the model takes a while)
            if _up(svc) or started[svc].poll() is not None: break
            time.sleep(1)
    return started


def _call(service, method, path, timeout=300, **kw):
    url = SERVICES[service]
    try:
        r = requests.request(method, url + path, timeout=timeout, **kw)
    except requests.ConnectionError:
        raise ServiceError(f"Cannot reach the {service} service at {url}. Start it with `.venv/bin/python app/{service}/server.py` "
                           f"(or `zsh app/run_all.sh` for everything).")
    if not r.ok:
        try: detail = r.json().get("detail") or r.json().get("message") or r.text
        except ValueError: detail = r.text
        raise ServiceError(f"The {service} service answered {r.status_code}: {detail}")
    return r.json()


# Successful responses are cached on the exact request (the services' answers never change while they run); errors are not.
@st.cache_data(show_spinner=False)
def _get_cached(service, path, params_json):
    return _call(service, "GET", path, params=json.loads(params_json))


@st.cache_data(show_spinner=False)
def _post_cached(service, path, body_json):
    return _call(service, "POST", path, json=json.loads(body_json))


def _guard(fn, soft):
    try:
        return fn()
    except ServiceError as e:
        if soft:
            st.warning(str(e)); return None
        st.error(str(e)); st.stop()


def api_get(service, path, soft=False, **params):
    """GET from a service. soft=True: show a warning and return None if it fails (the rest of the page still works)."""
    return _guard(lambda: _get_cached(service, path, json.dumps(params, sort_keys=True)), soft)


def api_post(service, path, body, soft=False):
    return _guard(lambda: _post_cached(service, path, json.dumps(body, sort_keys=True)), soft)


def api_live(service, path, body=None, timeout=3600):
    """Not cached: for calls whose answer changes every time (running a real LLM, which LLMs are available now).
    A failure shows a warning and returns None, so the rest of the page still works."""
    return _guard(lambda: _call(service, "POST" if body is not None else "GET", path, timeout=timeout,
                                **({"json": body} if body is not None else {})), soft=True)
