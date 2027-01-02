"""V2. Predict the nDCG gain before paying for cross-encoder inference."""
import json
from pathlib import Path

import numpy as np

from baseline import ROOT, tokens
from neural import rerank

MODEL = ROOT / "results/v2/router.json"
NAMES = ("query_terms", "cosine_gap", "same_first", "top3_common", "top10_common",
         "top30_common", "sparse_first_in_dense", "dense_first_in_sparse",
         "fusion_first_in_sparse", "fusion_first_in_dense", "rank_agreement")
DEPTHS = (0, 10, 20)


def features(question, hits):
    """Only the initial retrieval results are available at decision time."""
    left, right = hits["bm25"], hits["dense"]
    top = hits["rrf"][0]
    a = {doc: 1 / i for i, doc in enumerate(left, 1)}
    b = {doc: 1 / i for i, doc in enumerate(right, 1)}
    first = left[0] if left else None
    return [len(set(tokens(question))), hits["gap"], int(first == right[0]),
            *(len(set(left[:k]) & set(right[:k])) for k in (3, 10, 30)),
            b.get(first, 0), a.get(right[0], 0), a.get(top, 0), b.get(top, 0),
            sum(a[d] * b.get(d, 0) for d in left[:10])]


def rank_action(candidates, scores, depth, weight):
    """Blend reciprocal ranks within the prefix. At zero cost return RRF."""
    if depth not in DEPTHS or not 0 <= weight <= 1:
        raise ValueError("Bad routing action")
    if depth == 0:
        return candidates[:]
    cross = rerank(candidates, scores[:depth], depth)
    positions = {doc: i for i, doc in enumerate(cross, 1)}
    prior = {doc: i for i, doc in enumerate(candidates[:depth], 1)}
    def value(doc):
        return weight / (10 + positions[doc]) + (1-weight) / (10 + prior[doc])
    return sorted(candidates[:depth], key=value, reverse=True)


def fit(x, gains, weight):
    """Two ridge regressions with unpenalized intercepts, fitted on train only."""
    x, y = np.asarray(x, dtype=float), np.asarray(gains, dtype=float)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1
    z = (x - mean) / scale
    coef = np.linalg.solve(z.T @ z + 50 * np.eye(z.shape[1]), z.T @ (y-y.mean(axis=0)))
    return dict(features=list(NAMES), mean=mean.tolist(), scale=scale.tolist(),
                coef=coef.tolist(), intercept=y.mean(axis=0).tolist(),
                weight=weight, penalty=0.0)


def predict(x, model):
    z = (np.asarray(x) - model["mean"]) / model["scale"]
    return z @ model["coef"] + model["intercept"]


def decide(x, model):
    gains = predict(x, model)
    # Per 10 pairs the learned policy charges a validation-selected cost.
    utility = [0., gains[0] - model["penalty"], gains[1] - 2 * model["penalty"]]
    return DEPTHS[int(np.argmax(utility))], gains.tolist()


def load_router(path=MODEL):
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if model["features"] != list(NAMES):
        raise ValueError("Incompatible router weights")
    return model
