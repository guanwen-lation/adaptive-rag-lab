"""Fit/select on train/dev, freeze, then independently evaluate a group holdout."""
import argparse
import csv
import hashlib
import json
from collections import Counter

import numpy as np

from baseline import ROOT, load, metrics
from neural import CACHE, rerank
from router import DEPTHS, MODEL, decide, fit, load_router, rank_action
from v2_split import partition

OUT = MODEL.parent
SCORES = ("recall", "rr", "ndcg")
PENALTIES = (0., .0025, .005, .01, .015, .02, .03, .04, .06, .08, .12, .2, 1.0)


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inputs(split, groups):
    rows = json.loads((CACHE / f"v2-{split}.json").read_text(encoding="utf-8"))
    if [(r["qid"], r["group"]) for r in rows] != list(groups[split].items()):
        raise ValueError("Cache does not match frozen split")
    return rows


def quality(rows, gold, weight):
    return np.array([[metrics(rank_action(r["candidates"], r["scores"], d, weight),
                              gold[r["qid"]])[2] for d in DEPTHS] for r in rows])


def train_model(groups, gold):
    train, dev = (inputs(s, groups) for s in ("train", "dev"))
    candidates = []
    grid = []
    for weight in (.5, 1.0):
        y = quality(train, gold, weight)
        model = fit([r["x"] for r in train], y[:, 1:] - y[:, :1], weight)
        validation = quality(dev, gold, weight)
        for penalty in PENALTIES:
            m = dict(model, penalty=penalty)
            depths = [decide(r["x"], m)[0] for r in dev]
            score = float(np.mean([row[d//10] for row,d in zip(validation, depths)]))
            cost = sum(depths)/len(depths)
            grid.append(dict(weight=weight, penalty=penalty, ndcg=score, mean_depth=cost))
            if cost <= 10:
                candidates.append(((score, -cost, -weight, -penalty), m))
    table(OUT / "grid.csv", grid)
    _, selected = max(candidates, key=lambda item:item[0])
    write(MODEL, selected)
    print("Selected weight", selected["weight"], "penalty", selected["penalty"])
    return selected


def paired_interval(diffs, rows):
    # Cluster bootstrap. Draw document groups, and keep all claims within each group.
    keys, idx = np.unique([r["group"] for r in rows], return_inverse=True)
    totals, counts = np.bincount(idx, weights=diffs), np.bincount(idx)
    draws = np.random.default_rng(42).integers(len(keys), size=(5000, len(keys)))
    deltas = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(deltas, [.025, .975]).tolist()


def evaluate(split, groups, gold, model):
    rows = inputs(split, groups)
    details = []
    predictions = []
    for r in rows:
        depth, gains = decide(r["x"], model)
        candidates = r["candidates"]
        methods = {"rrf": (0, candidates),
                   "tiny20": (20, rerank(candidates, r["tiny"], 20)),
                   "strong20": (20, rerank(candidates, r["scores"], 20))}
        for name, k in [("always10",10), ("always20",20), ("router",depth)]:
            methods[name] = (k, rank_action(candidates, r["scores"], k, model["weight"]))
        predictions.append(dict(qid=r["qid"], **{"gain10":gains[0], "gain20":gains[1]},
                                depth=depth, overlap=r["x"][4], gap=r["x"][1]))
        for name, (k, ranking) in methods.items():
            values = metrics(ranking, gold[r["qid"]])
            details.append(dict(qid=r["qid"], group=r["group"], method=name, depth=k,
                                **dict(zip(SCORES, values)), top10=" ".join(ranking[:10]),
                                prefix_ms=None if name=="tiny20" else r["ms"][k//10]))
    table(OUT / (split + ".csv"), details)
    table(OUT / (split + "-routes.csv"), predictions)
    scores, means = {}, {}
    for name in methods:
        records = [entry for entry in details if entry["method"]==name]
        scores[name] = np.array([r["ndcg"] for r in records])
        means[name] = {k: float(np.mean([r[k] for r in records])) for k in (*SCORES,"depth")}
        if name != "tiny20":
            time = [entry["prefix_ms"] for entry in records]
            means[name].update(ms=float(np.mean(time)), p95=float(np.percentile(time,95)))
    counts = Counter(p["depth"] for p in predictions)
    expectation = sum(counts[k]*scores[name]/len(rows) for k,name in
                      zip(DEPTHS, ("rrf", "always10", "always20")))
    diffs = scores["router"] - scores["rrf"]
    summary = dict(n=len(rows), groups=len(set(groups[split].values())),
                   model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                   weight=model["weight"], penalty=model["penalty"], means=means,
                   counts={str(k):counts[k] for k in DEPTHS},
                   random_mean=float(expectation.mean()), delta=float(diffs.mean()),
                   ci=paired_interval(diffs, rows), wins=int(sum(diffs>0)),
                   losses=int(sum(diffs<0)), ties=int(sum(diffs==0)))
    write(OUT / (split + ".json"), summary)
    print(split, json.dumps(summary, ensure_ascii=False))


def pack_site():
    bundle = {}
    for name in ("dev", "holdout"):
        data = json.loads((OUT / f"{name}.json").read_text())
        if data["model_sha256"] != hashlib.sha256(MODEL.read_bytes()).hexdigest():
            raise ValueError("Refresh both summaries with the same frozen model")
        with (OUT / f"{name}-routes.csv").open(encoding="utf-8") as f:
            cases = {r["qid"]: [int(r["depth"]), round(float(r["gain10"]),6),
                                round(float(r["gain20"]),6),int(r["overlap"])] for r in csv.DictReader(f)}
        with (OUT / f"{name}.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["method"] in ("rrf","always10","always20","router"):
                    cases[r["qid"]].append(round(float(r["ndcg"]),6))
        bundle[name] = dict(stats=data, cases=cases)
    content = "const ROUTING = " + json.dumps(bundle, separators=(",",":")) + ";\n"
    (ROOT / "docs/routing.js").write_text(content, encoding="utf-8")


def run(stage):
    _, questions, gold, dev = load()
    groups = partition(questions, gold, dev)
    OUT.mkdir(exist_ok=True, parents=True)
    if stage == "train":
        model = train_model(groups, gold)
        evaluate("dev", groups, gold, model)
    else:
        evaluate("holdout", groups, gold, load_router())
        pack_site()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["train", "holdout"])
    run(p.parse_args().stage)
