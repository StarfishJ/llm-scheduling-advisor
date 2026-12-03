# Count a typed prompt's input tokens with each LLM's own tokenizer, the way vLLM does, instead of estimating from characters.
# The model was trained on ML.ENERGY's recorded input_len, so the app should feed it the same quantity. A single characters->tokens
# ratio under-counted Chinese/Japanese/Korean prompts by ~2.5x (ML.ENERGY: ~0.63 tokens per character there vs ~0.25 otherwise).
#   .venv/bin/python -I app/predictor/build_tokenizers.py      (needs internet once; writes data/tokenizers/ + data/tokenizers.json)
# For each LLM: download tokenizer.json (official repo; for gated Meta / Google repos an ungated copy of the same file),
# then check it on ML.ENERGY's single-turn prompts: offset = median(recorded input_len - our count), usually the 1 start token.
# An LLM without a tokenizer is not offered for typed prompts (no guessing from characters).
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, requests
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent; OUT = HERE / "data/tokenizers"; OUT.mkdir(parents=True, exist_ok=True)
ROOT = HERE.parents[1]
SOURCE = {   # LLM -> repo with its tokenizer.json (same file as the official one; gated repos replaced by unsloth copies)
    "meta-llama/Llama-3.1-8B-Instruct": "unsloth/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-70B-Instruct": "unsloth/Meta-Llama-3.1-70B-Instruct",
    "meta-llama/Llama-3.1-405B-Instruct": "unsloth/Meta-Llama-3.1-405B-Instruct-bnb-4bit", "meta-llama/Llama-3.1-405B-Instruct-FP8": "unsloth/Meta-Llama-3.1-405B-Instruct-bnb-4bit",
    "meta-llama/Llama-3.3-70B-Instruct": "unsloth/Llama-3.3-70B-Instruct",
    "meta-llama/Llama-4-Scout-17B-16E-Instruct": "unsloth/Llama-4-Scout-17B-16E-Instruct",
    "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8": "unsloth/Llama-4-Maverick-17B-128E-Instruct",
    "google/gemma-3-12b-it": "unsloth/gemma-3-12b-it", "google/gemma-3-27b-it": "unsloth/gemma-3-27b-it",
}


def normalize(p):   # as in build.py
    if p.startswith("["):
        try: return "\n".join(str(t) for t in json.loads(p))
        except ValueError: pass
    return p


def fetch(repo):
    r = requests.get(f"https://huggingface.co/{repo}/resolve/main/tokenizer.json", timeout=300); r.raise_for_status(); return r.content


if __name__ == "__main__":
    df = pd.read_parquet(ROOT / "data/ml_energy_benchmark_v3/derived/requests_text.parquet")
    df = df.drop_duplicates(["model_id", "prompt"]).copy(); df["text"] = df.prompt.map(normalize)
    # single-turn prompts only for the check (multi-turn chat adds separator tokens between turns)
    def turns(p):
        try: return len(json.loads(p)) if p.startswith("[") else 1
        except ValueError: return 1
    df["multi"] = df.prompt.map(turns) > 1
    info, by_hash = {}, {}
    for m in sorted(df.model_id.unique()):
        repo = SOURCE.get(m, m)
        try: raw = fetch(repo)
        except Exception as e: print(f"{m}: no tokenizer ({e}); the app will not predict for it"); continue
        h = hashlib.sha256(raw).hexdigest()[:16]; f = OUT / f"{h}.json"
        if not f.exists(): f.write_bytes(raw)
        tk = by_hash.setdefault(h, Tokenizer.from_file(str(f)))
        g = df[(df.model_id == m) & ~df.multi]
        n = np.array([len(e.ids) for e in tk.encode_batch(g.text.tolist(), add_special_tokens=False)])
        diff = g.input_len.values - n; off = int(np.median(diff)); err = np.abs(diff - off)
        ratio = (g.input_len / g.text.str.len()).median(); old = np.abs(np.log(np.maximum(1, ratio * g.text.str.len()) / g.input_len))
        info[m] = dict(file=f.name, source=repo, offset=off, n_checked=int(len(g)), exact=float(np.mean(err == 0)), within2=float(np.mean(err <= 2)),
                       median_rel_err=float(np.median(err / g.input_len)), ratio_median_rel_err=float(np.median(np.exp(old) - 1)))
        print(f"{m:52s} {repo:48s} offset {off:+d}  exact {info[m]['exact']:.0%}  within 2 tokens {info[m]['within2']:.0%}  "
              f"(median error {info[m]['median_rel_err']:.1%}; characters ratio {info[m]['ratio_median_rel_err']:.1%})", flush=True)
    json.dump(info, open(HERE / "data/tokenizers.json", "w"), indent=1)
    print(f"\n{len(info)} of {df.model_id.nunique()} LLMs, {len(by_hash)} distinct tokenizers, "
          f"{sum(p.stat().st_size for p in OUT.glob('*.json')) / 1e6:.0f} MB in {OUT.relative_to(ROOT)}")
