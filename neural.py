"""CPU inference. One query at a time, 10 pairs per reranking batch."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from baseline import ROOT, BM25

CACHE = ROOT / ".cache"
LIMIT = 192
BATCH = 10


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class Encoder:
    def __init__(self, name):
        folder = ROOT / ".models" / name
        self.model = session(folder / "weights.onnx")
        self.tokenizer = Tokenizer.from_file(str(folder / "vocab.json"))
        self.tokenizer.enable_truncation(max_length=LIMIT)
        self.tokenizer.enable_padding()
        self.dense = name == "dense"

    def predict(self, rows):
        # 一行是单段文本（双编码器）或 (查询, 文档)（交叉编码器）。
        batch = self.tokenizer.encode_batch(rows)
        data = {key: np.asarray([getattr(x, field) for x in batch], dtype=np.int64)
                for key, field in [("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                   ("token_type_ids", "type_ids")]}
        inputs = {i.name: data[i.name] for i in self.model.get_inputs()}
        out = self.model.run(None, inputs)[0]
        if not self.dense:
            return out.reshape(-1)
        # 仅对有效词元取均值，得到每段文本的方向向量。
        mask = data["attention_mask"][:, :, None].astype(np.float32)
        pooled = (out * mask).sum(axis=1) / mask.sum(axis=1)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)


def document_vectors(encoder, docs, path):
    CACHE.mkdir(exist_ok=True)
    if path.exists():
        vectors = np.load(path, allow_pickle=False)
        if vectors.shape != (len(docs), 384):
            raise ValueError("Unexpected index shape. Rebuild the index.")
        return vectors
    texts = list(docs.values())
    blocks = []
    for i in range(0, len(texts), 16):
        if i % 320 == 0:
            print("Encoding", i, "/", len(texts), flush=True)
        blocks.append(encoder.predict(texts[i:i+16]))
    vectors = np.concatenate(blocks)
    with path.with_suffix(".part").open("wb") as f:
        np.save(f, vectors)
    path.with_suffix(".part").replace(path)
    return vectors


def fuse(left, right, k=60):
    """Reciprocal Rank Fusion. Missing documents contribute 0 on that side."""
    scores = {}
    for ranking in (left, right):
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0) + 1 / (k + rank)
    return sorted(scores, key=lambda doc: (-scores[doc], doc))


class Pipeline:
    def __init__(self, docs):
        self.docs = docs
        self.ids = list(docs)
        self.bm25 = BM25(docs)
        self.encoder = Encoder("dense")
        self.cross = Encoder("cross")
        self.vectors = document_vectors(self.encoder, docs, CACHE / "minilm-192-v1.npy")

    def retrieve(self, query):
        sparse = [doc for doc, _ in self.bm25.search(query, 100)]
        vector = self.encoder.predict([query])[0]
        cosine = self.vectors @ vector
        order = np.argsort(-cosine, kind="stable")[:100]
        dense = [self.ids[i] for i in order]
        fused = fuse(sparse, dense)[:40]
        overlap = len(set(sparse[:10]) & set(dense[:10]))
        gap = float(cosine[order[0]] - cosine[order[1]])
        return dict(bm25=sparse, dense=dense, rrf=fused, overlap=overlap, gap=gap)

    def score(self, query, candidates):
        # 固定每批 10 个，避免量化尺度随截断深度变化。
        scores = []
        for i in range(0, len(candidates), BATCH):
            pairs = [(query, self.docs[d]) for d in candidates[i:i+BATCH]]
            scores.extend(self.cross.predict(pairs).tolist())
        return scores


def rerank(candidates, scores, depth):
    if not (0 < depth <= len(scores) <= len(candidates)):
        raise ValueError("Invalid depth or missing scores")
    order = sorted(range(depth), key=lambda j: -scores[j])
    return [candidates[j] for j in order]


if __name__ == "__main__":
    from baseline import load
    pipeline = Pipeline(load()[0])
    print("Index", pipeline.vectors.shape)
