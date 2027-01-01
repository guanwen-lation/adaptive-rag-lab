"""Run the preregistered batch experiment on dev, then explicitly on test."""
import argparse
import csv
import hashlib
import json
import platform
import random
import statistics
import time
import zipfile
from collections import Counter, defaultdict

import numpy as np
import onnxruntime as ort
import tokenizers

from baseline import ROOT, load, metrics
from neural import Pipeline, rerank, CACHE

OUT = ROOT / "results"
SEED = 42
METHODS = ("bm25", "dense", "rrf", "fixed10", "fixed20", "fixed40", "random", "gap", "adaptive")
EXCLUDED_TRAIN = {"871", "1291"}  # These texts recur under test IDs 870 and 1292.


def training_ids(train, dev):
    return sorted(set(train) - set(dev) - EXCLUDED_TRAIN)


def split_data(split):
    docs, queries, train, dev = load()
    if split == "dev":
        return docs, queries, {q: train[q] for q in dev}
    if split != "test":
        raise ValueError(split)
    test = defaultdict(set)
    with zipfile.ZipFile(ROOT / "scifact.zip") as z:
        for line in z.read("scifact/qrels/test.tsv").decode().splitlines()[1:]:
            q, d, label = line.split()
            if int(label) > 0:
                test[q].add(d)
    retained = training_ids(train, dev) + dev
    common = {queries[q] for q in retained} & {queries[q] for q in test}
    if set(retained) & test.keys() or common:
        raise ValueError(f"Training/test overlap, exact texts: {len(common)}")
    return docs, queries, {q: test[q] for q in sorted(test)}


def allocate(rows, policy):
    """Only first-stage signals enter here, never judgments or cross-encoder scores."""
    if len(rows) % 3:
        raise ValueError("For this experiment use a batch size divisible by three")
    indices = list(range(len(rows)))
    if policy == "random":
        random.Random(SEED).shuffle(indices)
    else:
        feature = {"adaptive": "overlap", "gap": "gap"}[policy]
        indices.sort(key=lambda i: (rows[i][feature], tie(rows[i])))
    depths = [10] * len(rows)
    for i in indices[:len(rows)//3]:
        depths[i] = 40
    return depths


def tie(row):
    return hashlib.sha256(row["qid"].encode()).hexdigest()


def observe(pipe, qid, question):
    start = time.perf_counter()
    row = pipe.retrieve(question)
    row["qid"] = qid
    row["ms"] = {"0": (time.perf_counter() - start) * 1000}
    row["scores"] = []
    for i in range(0, 40, 10):
        row["scores"].extend(pipe.score(question, row["rrf"][i:i+10]))
        row["ms"][str(i+10)] = (time.perf_counter() - start) * 1000
    return row


def rank(hits, gold):
    return next((i for i, d in enumerate(hits, 1) if d in gold), None)


def evaluate(row, gold, method, depth):
    hits = rerank(row["rrf"], row["scores"], depth) if depth else row[method]
    recall, rr, ndcg = metrics(hits, gold)
    return dict(qid=row["qid"], method=method, depth=depth, recall=recall, rr=rr,
                ndcg=ndcg, ms=None if method in ("bm25","dense") else row["ms"][str(depth)],
                first=rank(hits, gold),
                rrf_first=rank(row["rrf"], gold), overlap=row["overlap"], gap=row["gap"],
                top10=" ".join(hits[:10]))


def bootstrap(rows, scores):
    # Each bootstrap sample is a new batch. Reapply the quota, including ties.
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["overlap"], tie(rows[i])))
    v = {d: np.array([x["ndcg"] for x in scores["fixed"+str(d)]])[order] for d in (10,20,40)}
    n = len(rows)
    rng = np.random.default_rng(SEED)
    draws = np.sort(rng.integers(0, n, size=(5000, n)), axis=1)
    wide, narrow = draws[:, :n//3], draws[:, n//3:]
    diffs = ((v[40]-v[20])[wide].sum(axis=1) + (v[10]-v[20])[narrow].sum(axis=1)) / n
    return np.quantile(diffs, [.025, .975]).tolist()


def diagnose(item):
    if item["rrf_first"] is None:
        return "missing40"
    if item["rrf_first"] > item["depth"]:
        return "cut_off"
    if item["first"] > 10:
        return "reranked_out"
    return "hit"


def summarize(rows, gold):
    scores, means = {}, {}
    for method in METHODS:
        if method in ("gap", "adaptive", "random"):
            depths = allocate(rows, method)
        else:
            depths = [int(method[5:]) if method.startswith("fixed") else 0] * len(rows)
        results = [evaluate(r, gold[r["qid"]], method, d) for r, d in zip(rows, depths)]
        scores[method] = results
        means[method] = {k: statistics.mean(x[k] for x in results)
                         for k in ("recall", "rr", "ndcg", "depth")}
        times = [r["ms"] for r in results if r["ms"] is not None]
        means[method]["ms"] = statistics.mean(times) if times else None
        means[method]["p95"] = float(np.percentile(times, 95)) if times else None
    diffs = [a["ndcg"] - b["ndcg"] for a,b in zip(scores["adaptive"], scores["fixed20"])]
    stats = dict(n=len(rows), means=means, delta=statistics.mean(diffs),
                 ci=bootstrap(rows, scores), wins=sum(d > 0 for d in diffs),
                 ties=diffs.count(0), losses=sum(d < 0 for d in diffs),
                 errors=Counter(map(diagnose, scores["adaptive"])),
                 random_expectation=(2*means["fixed10"]["ndcg"]+means["fixed40"]["ndcg"])/3,
                 runtime=dict(python=platform.python_version(), numpy=np.__version__,
                              onnxruntime=ort.__version__, tokenizers=tokenizers.__version__,
                              system=platform.system(), machine=platform.machine()))
    return scores, stats


def run(split, replay=False):
    docs, queries, gold = split_data(split)
    path = CACHE / f"{split}.json"
    if replay:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if [r["qid"] for r in rows] != list(gold):
            raise ValueError("Wrong cache for this split")
    else:
        pipe = Pipeline(docs)
        rows = []
        for qid in gold:
            rows.append(observe(pipe, qid, queries[qid]))
            if len(rows) % 25 == 0:
                print(split, len(rows), "/", len(gold), flush=True)
        path.write_text(json.dumps(rows), encoding="utf-8")
    scores, stats = summarize(rows, gold)
    OUT.mkdir(exist_ok=True)
    with (OUT / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scores["bm25"][0]))
        writer.writeheader()
        for method in METHODS:
            writer.writerows(scores[method])
    report = json.dumps(stats, indent=2)
    (OUT / f"{split}.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--replay", action="store_true", help="Recompute metrics from local observations")
    args = parser.parse_args()
    run(args.split, args.replay)
