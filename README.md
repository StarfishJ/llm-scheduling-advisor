# LLM Scheduling Advisor

CS 6983 Practical AI course project · Yuchen Huang, Yifan Tian, Wenxuan Yang

LLM servers such as vLLM answer requests in arrival order, so one long answer can hold up many short ones. This app predicts how long each answer will be from the prompt alone (a LightGBM model trained on the ML.ENERGY Benchmark v3), then simulates whether letting the short requests go first makes a given server faster, without letting anyone wait too long.

**Pages**

- **Analyze a prompt**: the predicted answer length for up to 6 LLMs, with a likely range; the request type is detected from the prompt. A live check sends the prompt to a real LLM and compares the real length with the prediction (offline: a local Ollama LLM; online: Google AI Studio's free Gemma 4, as a reference). At the bottom: how accurate the prediction is.
- **Scheduling advisor**: pick an LLM, GPUs, concurrency limit and traffic; every ordering rule is simulated on real requests, and the app recommends one (or keeping arrival order) within your limit on the longest wait.

## Run it locally

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
zsh app/run_all.sh          # predictor :8001, scheduler :8002, app http://localhost:8501
```

The front end also starts the two services itself if they are not running, so `.venv/bin/streamlit run app/frontend/app.py` works on its own.

Optional, for the live check: Ollama with `ollama pull llama3.1:8b` (offline), and/or a free key from https://aistudio.google.com in `app/.env` as `GEMINI_API_KEY=...` (online). Keep that file private.

## Deploy on Streamlit Community Cloud

- Main file: `app/frontend/app.py`; dependencies: `requirements.txt` at the repository root.
- Python version (Advanced settings): one that has wheels for scikit-learn 1.9.1 and LightGBM 4.7.0, which the saved models need.
- Secrets (optional, for the online live check): `GEMINI_API_KEY = "..."`. Keep the app private: every viewer's live check uses that key.
- The offline live check needs Ollama, which Streamlit Cloud cannot run; the page says so.

## Layout

```
app/frontend/    Streamlit app (Yifan Tian)
app/predictor/   length prediction service, Flask/Connexion API at :8001/api/ui (Yuchen Huang)
app/scheduler/   server measurements and scheduling simulator, Flask/Connexion API at :8002/api/ui (Wenxuan Yang)
app/tests/       API and UI tests (run with the services up)
app/README.md    services, endpoints, data each one owns, how to rebuild the data
```

The data files in `app/*/data` are built from the ML.ENERGY Benchmark v3 (https://huggingface.co/datasets/ml-energy/benchmark-v3, access by request) by the `build*.py` scripts; the raw data and the training code are not in this repository.
