"""用 Python 标准库实现 BM25 排序与验证集评估。"""
import csv
import hashlib
import json
import math
import re
import statistics
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, docs):
        self.postings = defaultdict(list)
        self.length = {}
        for doc_id, text in docs.items():
            words = tokens(text)
            self.length[doc_id] = len(words)
            for word, count in Counter(words).items():
                self.postings[word].append((doc_id, count))
        self.avg = statistics.mean(self.length.values()) or 1

    def search(self, query, k=10, k1=1.2, b=0.75):
        scores = Counter()
        n = len(self.length)
        for word in sorted(set(tokens(query))):
            hits = self.postings.get(word, [])
            # 出现在越少文档中的词，区分能力越强。
            idf = math.log(1 + (n - len(hits) + 0.5) / (len(hits) + 0.5))
            for doc_id, tf in hits:
                norm = 1 - b + b * self.length[doc_id] / self.avg
                scores[doc_id] += idf * tf * (k1 + 1) / (tf + k1 * norm)
        return scores.most_common(k)


def metrics(ranked, gold):
    # 二值相关性。没有检索到正确文档时，三个指标均为零。
    ranks = [i for i, doc in enumerate(ranked[:10], 1) if doc in gold]
    dcg = sum(1 / math.log2(i + 1) for i in ranks)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(10, len(gold)) + 1))
    return len(ranks) / len(gold), 1 / ranks[0] if ranks else 0, dcg / ideal


def load():
    path = ROOT / "scifact.zip"
    if hashlib.md5(path.read_bytes()).hexdigest() != "5f7d1de60b170fc8027bb7898e2efca1":
        raise ValueError("SciFact 文件校验失败")
    with zipfile.ZipFile(path) as z:
        def rows(name):
            return [json.loads(line) for line in z.open("scifact/" + name + ".jsonl")]
        docs = {r["_id"]: r["title"] + " " + r["text"] for r in rows("corpus")}
        queries = {r["_id"]: r["text"] for r in rows("queries")}
        gold = defaultdict(set)
        for line in z.read("scifact/qrels/train.tsv").decode().splitlines()[1:]:
            q, doc, label = line.split()
            if int(label) > 0:
                gold[q].add(doc)
    # 按查询文本固定划分。相同文本进入同一组。
    dev = [q for q in sorted(gold) if int(hashlib.sha256(queries[q].encode()).hexdigest(), 16) % 5 == 0]
    return docs, queries, gold, dev


def run():
    docs, queries, gold, dev = load()
    engine = BM25(docs)
    records = []
    for q in dev:
        start = time.perf_counter()
        hits = engine.search(queries[q])
        elapsed = 1000 * (time.perf_counter() - start)
        ids = [doc for doc, score in hits]
        records.append([q, *metrics(ids, gold[q]), elapsed, queries[q], " ".join(sorted(gold[q])),
                        " ".join(ids), docs[ids[0]][:160] if ids else ""])
    with (ROOT / "dev.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid","Recall@10","RR@10","nDCG@10","search_ms","query","relevant","top10","first_preview"])
        w.writerows(records)
    times = sorted(r[4] for r in records)
    print(f"SciFact | docs={len(docs)} train_queries={len(gold)} dev={len(dev)}")
    for j, name in enumerate(["Recall@10","MRR@10","nDCG@10"], 1):
        print(name, round(statistics.mean(r[j] for r in records), 4))
    print("Search P95 (ms)", round(times[math.ceil(.95*len(times))-1], 2))


if __name__ == "__main__":
    run()
