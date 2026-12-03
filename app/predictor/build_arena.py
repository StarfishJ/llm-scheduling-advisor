# Lookup of real LMArena answers, so the prompt page can show the recorded answer length next to the prediction when a user
# pastes an LMArena prompt. Owner: Yuchen Huang.
#   .venv/bin/python -I app/predictor/build_arena.py      (after proposal_checks/external_validation_lmarena.py)
# Uses exactly the external-validation set (验证.md §9.17): single-turn LMArena 140k conversations answered by the 5 LLMs that are
# also in ML.ENERGY, with prompts that are in ML.ENERGY removed (exact or TF-IDF similarity >= 0.9), so the final model never saw
# them and the comparison is honest. Lengths were counted with each LLM's own tokenizer.
# Output: data/arena.parquet: key (hash of the prompt with whitespace collapsed), model_id, output_tokens.
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); from core import prompt_key


if __name__ == "__main__":
    d = pd.read_csv(ROOT / "proposal_checks/external_lmarena_detail.csv", usecols=["id", "llm", "output_tokens"])
    full = pd.concat([pd.read_parquet(f, columns=["id", "conversation_a"]) for f in sorted((ROOT / "data/external/lmarena_140k").glob("*.parquet"))])
    first = {i: "\n".join(p["text"] or "" for p in c[0]["content"]).strip() for i, c in zip(full.id, full.conversation_a)}
    d["key"] = [prompt_key(first[i]) for i in d.id]
    out = d.rename(columns={"llm": "model_id"})[["key", "model_id", "output_tokens"]]
    out.to_parquet(HERE / "data/arena.parquet", index=False)
    print(f"{len(out)} answers, {out.key.nunique()} prompts, {out.model_id.nunique()} LLMs -> data/arena.parquet")
