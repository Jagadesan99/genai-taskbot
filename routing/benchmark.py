"""Banking77: estimate how much work a support queue can safely automate."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

URL = ("https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
       "57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/")
DIGEST = {
    "train": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}


def load(split):
    path = Path(__file__).parent / ".cache" / (split + ".csv")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with urlopen(URL + path.name, timeout=30) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    if sha256(raw).hexdigest() != DIGEST[split]:
        raise ValueError(f"Unexpected bytes for {split}")
    if not path.exists():
        path.write_bytes(raw)
    return pd.read_csv(path)


def key(text):
    return text.str.lower().str.replace(r"[\W_]+", " ", regex=True).str.strip()


def pipeline(chars=True):
    features = [("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True))]
    if chars:
        features.append(("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)))
    return make_pipeline(FeatureUnion(features), LinearSVC(C=2, random_state=7))


def ranked(scores):
    order = np.argsort(-scores, axis=1, kind="stable")[:, :3]
    top = np.take_along_axis(scores, order, axis=1)
    return order, top[:, 0] - top[:, 1]


def choose_threshold(gaps, correct, target=0.95):
    """Maximise coverage on a fixed validation grid. A margin is not a probability."""
    for cutoff in np.arange(0, 2.01, 0.02):
        keep = gaps >= cutoff
        if keep.sum() >= 100 and correct[keep].mean() >= target:
            return float(cutoff)
    raise ValueError("No threshold met the validation target")


def train():
    data = load("train")
    # Keep the first occurrence, so repeated messages cannot span the two folds.
    data = data[~key(data.text).duplicated()]
    fit, val = train_test_split(data, test_size=0.20, random_state=73, stratify=data.category)
    model = pipeline().fit(fit.text, fit.category)
    order, gap = ranked(model.decision_function(val.text))
    cutoff = choose_threshold(gap, model.classes_[order[:, 0]] == val.category.to_numpy())
    return fit, val, model, cutoff


def policy(gap, ok, cutoff):
    keep = gap >= cutoff
    return dict(margin=round(cutoff, 3), routed=int(keep.sum()),
                review=int((~keep).sum()), errors=int((keep & ~ok).sum()),
                coverage=round(float(keep.mean()), 4),
                routed_accuracy=round(float(ok[keep].mean()), 4) if keep.any() else None)


def main():
    fit, val, model, cutoff = train()
    test = load("test")
    overlap = key(test.text).isin(key(pd.concat([fit, val]).text))
    test = test[~overlap]
    labels = test.category.to_numpy()
    base = pipeline(False).fit(fit.text, fit.category)
    order, gap = ranked(model.decision_function(test.text))
    choices = model.classes_[order]
    pred = choices[:, 0]
    ok = pred == labels
    pairs = Counter(f"{a} -> {b}" for a, b in zip(labels, pred) if a != b)
    result = dict(fit=len(fit), validation=len(val), overlap_removed=int(overlap.sum()),
                  test=len(test), intents=len(model.classes_),
                  word_macro_f1=round(f1_score(labels, base.predict(test.text), average="macro"), 4),
                  combined_macro_f1=round(f1_score(labels, pred, average="macro"), 4),
                  top3_recall=round(float((choices == labels[:, None]).any(axis=1).mean()), 4),
                  selected=policy(gap, ok, cutoff),
                  sensitivity=[policy(gap, ok, c) for c in (0, .1, .25, .5, .75)],
                  common_errors=dict(pairs.most_common(8)))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
