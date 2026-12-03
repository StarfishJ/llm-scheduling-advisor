# Build the request-type classifier (owner: Yuchen Huang): from the prompt text alone, which request type's training data does a prompt
# look like (chat / reasoning / code completion)? The app predicts a length only when the prompt looks like the chosen request type,
# so every prediction it shows comes from a prompt style x request type x LLM that is in the training data. 验证.md §9.34.
# Run from the project root (~20 s):  .venv/bin/python app/predictor/build_type.py
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "data" / "type_clf.joblib"


def classifier():
    feats = make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                       TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=50000))
    return make_pipeline(feats, LogisticRegression(max_iter=3000, C=10, class_weight="balanced"))


if __name__ == "__main__":
    d = pd.read_parquet(ROOT / "data/ml_energy_benchmark_v3/derived/requests_text.parquet").drop_duplicates("prompt")[["prompt", "task"]]
    assert d.groupby("prompt").task.nunique().max() == 1, "a prompt with two request types: the labels are not clean"
    # 5-fold check over distinct prompts (reported in 验证.md §9.34), then the final classifier on every prompt
    cv = cross_val_predict(classifier(), d.prompt, d.task, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    acc = float(np.mean(cv == d.task.values))
    clf = classifier().fit(d.prompt, d.task)
    joblib.dump(dict(clf=clf, cv_accuracy=acc, n_prompts=len(d)), OUT)
    print(f"{len(d)} prompts, 5-fold accuracy {acc:.1%}; saved {OUT}")
