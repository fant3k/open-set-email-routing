"""Evaluate routing by proximity to the nearest cleaned training subject."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import f1_score

from routing import LABELS, fit_model, load_topics, split

BLOCK = 64
MID, NEAR = 0.5, 0.8
OUTPUT = Path(__file__).resolve().parent / "results" / "robustness.json"


def batches(rows):
    for start in range(0, len(rows), BLOCK):
        yield rows[start:start + BLOCK]


def evaluate(train, test):
    model = fit_model("combined", train)
    counts = CountVectorizer(analyzer="char", ngram_range=(3, 5))
    analyze = counts.build_analyzer()
    df = Counter()
    for row in train:
        df.update(set(analyze(row["text"])))

    blocks = []
    if df:
        counts.set_params(vocabulary={term: i for i, term in enumerate(df)})
        tfidf = TfidfTransformer()
        tfidf.idf_ = np.log((1 + len(train)) / (1 + np.array(list(df.values())))) + 1

        def vectors(rows):
            return tfidf.transform(counts.transform(r["text"] for r in rows))

        blocks = [vectors(batch).T.tocsc() for batch in batches(train)]

    truth, pred, scores = [], [], []
    for batch in batches(test):
        best = np.zeros(len(batch))
        if blocks:
            queries = vectors(batch)
            for block in blocks:
                similarities = (queries @ block).toarray()
                np.maximum(best, similarities.max(axis=1), out=best)
        scores.extend(best)
        truth.extend(r["label"] for r in batch)
        pred.extend(model.predict([r["text"] for r in batch]))

    scores = np.asarray(scores)
    truth, pred = np.asarray(truth), np.asarray(pred)
    groups = {
        "near": scores >= NEAR,
        "below_near": scores < NEAR,
        "midrange": (scores >= MID) & (scores < NEAR),
    }
    metrics = {}
    for name, mask in groups.items():
        metrics[name] = {
            "n": int(mask.sum()),
            "macro_f1": float(f1_score(truth[mask], pred[mask], labels=list(LABELS),
                                       average="macro", zero_division=0)) if mask.any() else None,
        }
    return {"n_train": len(train), "n_test": len(test), "groups": metrics}


def main():
    rows, _ = load_topics()
    result = {"near_min_inclusive": NEAR, "midrange_min_inclusive": MID,
              "midrange_max_exclusive": NEAR, "char_ngram_range": [3, 5], "years": {}}
    for year in (2019, 2022, 2025):
        train, _, test = split(rows, year)
        result["years"][str(year)] = evaluate(train, test)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
