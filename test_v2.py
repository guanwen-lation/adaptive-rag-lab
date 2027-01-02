"""V2 invariants including independent scoring of all released top-ten lists."""
import csv
import json
import unittest
from collections import Counter
from unittest.mock import Mock, patch

import numpy as np

from answer import Demo
from baseline import ROOT, load, metrics
from router import NAMES, decide, features, fit, load_router, rank_action
from v2 import OUT, paired_interval
from v2_split import partition


class RoutingTests(unittest.TestCase):
    def test_no_answer_leakage(self):
        row = dict(bm25=[], dense=["a","b"], gap=.1, rrf=["a","b"])
        x = features("foreign term", row)
        self.assertEqual(len(x), len(NAMES))
        row.update(qid="123", gold={"b"}, scores=[0,99], first=2)
        self.assertEqual(features("foreign term", row), x)

    def test_train_and_price(self):
        x = [[0]*len(NAMES)]*3
        m = fit(x, [[.02,.03]]*3, .5)
        self.assertEqual(decide(x[0],m)[0],20)
        self.assertEqual(decide(x[0],dict(m,penalty=.015))[0],10)
        self.assertEqual(decide(x[0],dict(m,penalty=.02))[0],0)
        self.assertEqual(rank_action(["a","b"],[],0,.5),["a","b"])

    def test_runtime_really_skips_work(self):
        demo = Demo.__new__(Demo)
        demo.router = load_router()
        docs = {str(i):"test" for i in range(20)}
        demo.pipe = Mock(docs=docs)
        demo.titles = docs
        demo.generator = Mock()
        demo.generator.generate.return_value = "test"
        hits = dict(rrf=list(docs), overlap=3)
        demo.strong = None
        with patch("answer.Encoder") as enc:
            enc.return_value.predict.return_value = np.arange(10)
            for k in (0,10,20):
                enc.return_value.predict.reset_mock()
                answer = demo.answer_from_hits("test", hits, k, v2=True)
                if not k:
                    enc.assert_not_called()
                self.assertEqual(enc.return_value.predict.call_count, k//10)
                self.assertEqual(len(answer["evidence"]), 3)
            demo.pipe.score.assert_not_called()

    def test_group_disjoint(self):
        q = dict(a="same", b="other", c="same", d="extra")
        gold = dict(a={"one"}, b={"one","two"}, c={"three"}, d={"two"})
        parts = partition(q,gold,["c"])
        self.assertEqual(set(parts["excluded"]), {"a","b","d"})

    def test_site_and_records(self):
        text = (ROOT/"docs/routing.js").read_text(encoding="utf-8")
        data = json.loads(text.split(" = ",1)[1].strip().removesuffix(";"))
        model = load_router()
        for split in ("dev","holdout"):
            stats = json.loads((OUT/f"{split}.json").read_text())
            self.assertEqual(stats,data[split]["stats"])
            with (OUT/f"{split}.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            scores = {(r["qid"], r["method"]):r for r in rows}
            cases = data[split]["cases"]
            self.assertEqual(len(cases), stats["n"])
            self.assertEqual(len(scores),stats["n"]*6)
            counts = Counter()
            delta, clustered = [], []
            for q,(k,g1,g2,overlap,base,v10,v20,actual) in cases.items():
                chosen = scores[q,"router"]
                counts[str(k)] += 1
                self.assertEqual(int(chosen["depth"]),k)
                p = model["penalty"]
                self.assertEqual(k,10*np.argmax([0,g1-p,g2-2*p]))
                self.assertEqual(chosen["top10"],scores[q,{0:"rrf",10:"always10",20:"always20"}[k]]["top10"])
                for value,method in zip((base,v10,v20,actual),("rrf","always10","always20","router")):
                    self.assertAlmostEqual(value,float(scores[q,method]["ndcg"]),delta=5.1e-7)
                delta.append(float(chosen["ndcg"])-float(scores[q,"rrf"]["ndcg"]))
                clustered.append(chosen)
            self.assertEqual(dict(counts),stats["counts"])
            np.testing.assert_allclose(paired_interval(delta,clustered),stats["ci"])
            self.assertAlmostEqual(np.mean(delta),stats["delta"])

    @unittest.skipUnless((ROOT/"scifact.zip").exists(), "Requires local SciFact")
    def test_real_partitions_and_metrics(self):
        _, q, gold, dev = load()
        groups = partition(q,gold,dev)
        texts, docs = set(), set()
        for s,n in [("train",374),("dev",141),("holdout",176)]:
            ids = groups[s]
            self.assertEqual(len(ids),n)
            keys = {q[i] for i in ids}
            positives = set().union(*(gold[i] for i in ids))
            self.assertFalse(texts & keys or docs & positives)
            texts.update(keys)
            docs.update(positives)
            if s=="train":
                continue
            with (OUT/f"{s}.csv").open(newline="") as f:
                for r in csv.DictReader(f):
                    self.assertEqual(ids[r["qid"]], r["group"])
                    hits = r["top10"].split()
                    self.assertEqual(len(set(hits)), 10)
                    for a,b in zip(metrics(hits,gold[r["qid"]]),("recall","rr","ndcg")):
                        self.assertAlmostEqual(a,float(r[b]))
