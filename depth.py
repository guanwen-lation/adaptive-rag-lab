from baseline import BM25, load, metrics, ROOT
import csv

assert metrics(["a", "b"], {"b"})[:2] == (1, 0.5)
assert metrics([], {"a"}) == (0, 0, 0)
assert metrics(["b"], {"a","b"})[:2] == (0.5, 1)
docs, queries, gold, dev = load()
engine = BM25(docs)
ranks = {}
with (ROOT / "depth.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["qid","first_relevant_rank","query","first_relevant_preview"])
    for q in dev:
        hits = engine.search(queries[q], len(docs))
        rank, doc = next(((i,d) for i,(d,s) in enumerate(hits,1) if d in gold[q]), (None,None))
        ranks[q] = rank
        w.writerow([q,rank,queries[q],docs.get(doc,"")[:200]])
for k in (1,10,20,40,100):
    print(f"Hit@{k}: {sum(r is not None and r <= k for r in ranks.values())}/{len(dev)}")
print("Query 1002 first relevant rank:", ranks["1002"])
