"""Collect score prefixes in an offline experiment, never on a live request."""
import argparse
import json
from time import perf_counter

from baseline import load
from neural import CACHE, Pipeline, Encoder
from router import features
from v2_split import partition


def collect(splits):
    docs, questions, gold, dev = load()
    groups = partition(questions, gold, dev)
    pipe = Pipeline(docs)
    strong = Encoder("strong")
    for split in splits:
        rows = []
        for qid, group in groups[split].items():
            query = questions[qid]
            start = perf_counter()
            hits = pipe.retrieve(query)
            x = features(query, hits)
            retrieval = 1000 * (perf_counter() - start)
            candidates = hits["rrf"][:20]
            tiny = pipe.score(query, candidates)
            scores, times = [], [retrieval]
            start = perf_counter()
            for i in (0, 10):
                pairs = [(query, docs[doc]) for doc in candidates[i:i+10]]
                scores.extend(strong.predict(pairs).tolist())
                times.append(retrieval + 1000 * (perf_counter() - start))
            rows.append(dict(qid=qid, group=group, x=x, candidates=candidates,
                             tiny=tiny, scores=scores, ms=times))
            if len(rows) % 40 == 0:
                print(split, len(rows), "/", len(groups[split]), flush=True)
        target = CACHE / f"v2-{split}.json"
        target.write_text(json.dumps(rows), encoding="utf-8")
        print("Saved", target.name, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["development", "holdout"])
    collect(["train", "dev"] if p.parse_args().stage == "development" else ["holdout"])
