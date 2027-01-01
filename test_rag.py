"""Unit tests and checks of the published, model-independent per-query results."""
import csv
import json
import math
import unittest
import statistics
from collections import Counter

from baseline import ROOT, BM25, metrics, load
from experiment import allocate, bootstrap, split_data, training_ids
from lessons import build
from neural import fuse, rerank


class UnitTests(unittest.TestCase):
    def test_tf_df(self):
        m = BM25(dict(d1="red red red apple", d2="green apple", d3="blue car"))
        self.assertEqual(m.postings["red"], [("d1", 3)])
        self.assertEqual(len(m.postings["apple"]), 2)
        self.assertAlmostEqual(m.search("red apple")[0][1], 1.7823364384)
        self.assertEqual(m.search("purple"), [])

    def test_metrics(self):
        recall, rr, ndcg = metrics(["x", "b"], {"a","b"})
        self.assertEqual((recall, rr), (0.5,0.5))
        self.assertAlmostEqual(ndcg, 1/(1+math.log2(3)))
        self.assertEqual(metrics(["x"]*10 + ["a"], {"a"}), (0,0,0))

    def test_fusion(self):
        self.assertEqual(fuse(["a","c"],["b","c"]), ["c","a","b"])

    def test_no_peeking(self):
        self.assertEqual(rerank(["x","y","z"], [1,1,99], 2), ["x","y"])
        with self.assertRaises(ValueError):
            rerank(["x"],[1],2)

    def test_budget(self):
        rows = [dict(qid=str(i), overlap=o, gap=o/10) for i,o in enumerate([5,1,4,0,7,8])]
        self.assertEqual(allocate(rows,"adaptive"), [10,40,10,40,10,10])
        for p in ("random","gap","adaptive"):
            self.assertEqual(sum(allocate(rows,p)),120)
        with self.assertRaises(ValueError):
            allocate(rows[:4],"adaptive")

    def test_public_results(self):
        for name in ("dev","test"):
            stats = json.loads((ROOT / "results" / f"{name}.json").read_text())
            with (ROOT / "results" / f"{name}.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            groups = {}
            for row in rows:
                groups.setdefault(row["method"], []).append(row)
            self.assertEqual(len(groups), 9)
            for method, group in groups.items():
                self.assertEqual(len(set(r["qid"] for r in group)), stats["n"])
                for key in ("depth","ndcg","rr","recall"):
                    self.assertAlmostEqual(statistics.mean(float(r[key]) for r in group),
                                           stats["means"][method][key])
            adaptive = groups["adaptive"]
            self.assertEqual(Counter(r["depth"] for r in adaptive),
                             {"10":2*stats["n"]//3,"40":stats["n"]//3})
            expected = allocate([dict(qid=r["qid"], overlap=int(r["overlap"])) for r in adaptive],"adaptive")
            self.assertEqual(expected,[int(r["depth"]) for r in adaptive])
            for i,row in enumerate(adaptive):
                self.assertEqual(row["top10"], groups["fixed"+row["depth"]][i]["top10"])
            fixed = {m:[{"ndcg":float(r["ndcg"])} for r in groups[m]] for m in ("fixed10","fixed20","fixed40")}
            bounds = bootstrap([dict(qid=r["qid"],overlap=int(r["overlap"])) for r in adaptive],fixed)
            for a,b in zip(bounds,stats["ci"]):
                self.assertAlmostEqual(a,b)

    def test_lessons(self):
        self.assertEqual(build(ROOT / "results"),(ROOT / "docs/data.js").read_text(encoding="utf-8"))

    @unittest.skipUnless((ROOT / "scifact.zip").exists(), "Download SciFact first")
    def test_splits_and_relevance(self):
        docs, query, train, dev = load()
        kept = training_ids(train,dev)
        _, _, test = split_data("test")
        self.assertEqual((len(docs),len(kept),len(dev),len(test)),(5183,666,141,300))
        self.assertFalse(set(query[q] for q in kept) & set(query[q] for q in dev))
        for split, gold in [("dev",train),("test",test)]:
            with (ROOT / "results" / f"{split}.csv").open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    hits = r["top10"].split()
                    self.assertEqual(len(set(hits)),10)
                    for v,k in zip(metrics(hits,gold[r["qid"]]), ("recall","rr","ndcg")):
                        self.assertAlmostEqual(v, float(r[k]))


if __name__ == "__main__":
    unittest.main()
