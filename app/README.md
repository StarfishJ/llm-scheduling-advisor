# LLM Scheduling Advisor: app

Three services, one per team member. Each has its own code, data, dependencies and port, and they talk only over HTTP (JSON).

```
  browser ──▶ frontend (Streamlit, :8501)                         Yifan Tian
                 │                         │
                 ▼                         ▼
   predictor (Connexion, :8001)  ◀──  scheduler (Connexion, :8002)
   Yuchen Huang                        Wenxuan Yang
   final length model, accuracy,       server measurements, simulator,
   long requests, replay set           recommendation, scheduling experiments
```

The scheduler asks the predictor for the requests it replays and their length estimates (`GET /replay`), so each piece of data has exactly one owner: everything produced by the length model lives in the predictor, everything measured on servers or simulated lives in the scheduler.

| Service | Owner | Endpoints (Swagger UI at `/api/ui/`) | Data it owns (built by its `build.py`) |
|---|---|---|---|
| `predictor/` | Yuchen Huang | `/health`, `/models`, `/predict`, `/speed`, `/replay`, `/lengths`, `/accuracy`, `/long-requests` | `predictor.joblib` (final LightGBM), `tokenizers/` (each LLM's tokenizer), `replay.parquet` (out-of-fold estimates for every request), `accuracy*.parquet` (from `training/results`) |
| `scheduler/` | Wenxuan Yang | `/health`, `/models`, `/setup`, `/hardware`, `/estimate`, `/capacity`, `/simulate`, `/matrix`, `/curve` | `configs.parquet` (per-token time and energy per server setup), `matrix.parquet`, `curve.parquet` (scheduling experiments), `request_times.parquet` (measured generation time of every request on each LLM's default setup) |
| `frontend/` | Yifan Tian | none; calls both services | none |

| Page | Calls |
|---|---|
| Analyze a prompt | predictor `/models`, `/predict`, `/speed`, `/live-models`, `/run-live`; at the bottom, how accurate the prediction is: predictor `/accuracy`, `/long-requests` |
| Scheduling advisor | scheduler `/models`, `/setup`, `/capacity`, `/simulate` (which calls predictor `/replay`); predictor `/speed` (cost of predicting); at the bottom, whether a better prediction would help: scheduler `/curve` |

Each backend follows the course's Connexion example: `server.py` starts it, `openapi.yaml` defines every endpoint, and `api.py` has one function per `operationId`; `core.py` does the actual work.

## Run

From the project root, all three at once:

```
zsh app/run_all.sh
```

Or each in its own terminal, in this order:

```
.venv/bin/python app/predictor/server.py      # http://localhost:8001/api/ui/
.venv/bin/python app/scheduler/server.py      # http://localhost:8002/api/ui/
.venv/bin/streamlit run app/frontend/app.py   # http://localhost:8501
```

Addresses come from environment variables, so the services can run on other machines or in containers: the front end reads `PREDICTOR_URL` and `SCHEDULER_URL`, the scheduler reads `PREDICTOR_URL` (defaults `http://127.0.0.1:8001/api` and `:8002/api`). If one service is down, the pages that need it say so and the rest keeps working.

### Live check with a real LLM (Analyze a prompt page)

The page can send the typed prompt to a real LLM and compare the real answer length with our prediction. The calls go through the
predictor service (`/api/live-models`, `/api/run-live`, code in `predictor/live.py`), so API keys stay on that machine. Set any of
these **before starting the predictor service** (or put the `KEY=value` lines in `app/.env`, which `run_all.sh` loads; keep that file private); providers that are not set up are simply not offered:

```
ollama serve; ollama pull llama3.1:8b; ollama pull qwen3:8b        # local, free (OLLAMA_URL, default http://localhost:11434)
export GEMINI_API_KEY=...                                         # Google AI Studio, free tier: Gemma 3 27B and 12B (chat), no local memory needed
export OPENAI_API_KEY=...                                         # ChatGPT models
export ANTHROPIC_API_KEY=...                                      # Claude models
export OPENAI_COMPAT_BASE_URL=https://openrouter.ai/api/v1        # any OpenAI-compatible API serving the open LLMs in our data
export OPENAI_COMPAT_API_KEY=...
```

Google AI Studio (free key from https://aistudio.google.com) serves gemma-3-27b-it and gemma-3-12b-it, which are in our chat data; its free tier may use what you send to improve Google products, so do not send private text. On Streamlit Community Cloud, put the key in the app's Secrets as `GEMINI_API_KEY = "..."` (top-level secrets are passed to the app as environment variables) and keep the app private, since every viewer's live check uses your quota.

Only the 27 LLMs in our data can be compared (local Ollama tags such as `llama3.1:8b`, `qwen3:8b`, `gemma3:27b`, `gpt-oss:20b`, or the same
LLMs on an OpenAI-compatible API). The page offers an LLM only when it is one of these 27 and its data has requests of the chosen type
like the typed prompt (the same rule as the model picker), so GPT and Claude, which have no training data, are not offered. API calls cost
money on your key.

## Rebuilding the data (offline, from the project root)

```
.venv/bin/python app/predictor/build.py       # final model + out-of-fold estimates + accuracy tables (~6 min)
.venv/bin/python app/predictor/build_long.py  # dedicated long/short classifiers for the long-request comparison on the prompt page (~9 min)
.venv/bin/python app/predictor/build_type.py  # request-type classifier: which type's training prompts a prompt looks like (~20 s)
.venv/bin/python app/predictor/build_tokenizers.py  # each LLM's tokenizer (needs internet once, ~170 MB), checked against the recorded token counts
.venv/bin/python app/predictor/server.py &    # the scheduler build reads the replay set from it
.venv/bin/python app/scheduler/build.py       # server measurements + scheduling matrix + curve
.venv/bin/python app/scheduler/build_request_times.py  # per-request times for /estimate (needs the 33 runs in scheduler/data/default_runs.csv, ~1.4 GB, from the gated ML.ENERGY dataset)
```

## Tests

With all three services running (from the project root):

```
.venv/bin/python -I app/tests/test_api.py   # ~700 checks (LIVE_RUN=1 also sends one real request to Ollama): every endpoint, all 27 LLMs, edge cases, invalid inputs rejected (~1 min)
.venv/bin/python -I app/tests/test_ui.py    # ~180 checks: clicks through every page's options in headless Chrome (~2 min)
```

Run both before a demo or after changing a service. Each prints the failed checks and exits with 1 if any fail.

## Working together

- Each person changes only their own folder.
- An `openapi.yaml` is a contract: Connexion checks every request against it, so a call that breaks it gets a 400 with the reason. Agree before changing a field another service uses (in particular `/replay`, which the scheduler depends on).
- Record what you did in `CONTRIBUTIONS.md` at the project root as you go.

## Related offline work (outside `app/`)

| Folder | Owner | Content |
|---|---|---|
| `training/` | Yuchen Huang | Model selection and evaluation (grid search, repeated holdout, ROC / cost matrix); its chosen settings and results feed `predictor/build.py` |
| `proposal_checks/idea1_*` | Wenxuan Yang | Simulator validation and the first predictor × rule experiments |
| `proposal_checks/app_old/` | – | Earlier app data (model of 2026-11-02 and its tables), kept for reference |
