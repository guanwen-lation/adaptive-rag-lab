"""One-question RAG demonstration. Run python answer.py "Your question"."""
import argparse
import re
import zipfile
import json

import numpy as np
from tokenizers import Tokenizer

from baseline import ROOT, load
from neural import Encoder, Pipeline, rerank, session
from router import decide, features, load_router, rank_action

EXAMPLE = "What is the primary energy-generating system in most eukaryotic cells?"


class Generator:
    def __init__(self):
        folder = ROOT / ".models/generator"
        self.vocab = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.vocab.enable_truncation(max_length=512)
        self.encoder = session(folder / "encoder_model_quantized.onnx")
        self.decoder = session(folder / "decoder_model_quantized.onnx")

    def generate(self, question, evidence):
        prompt = f"Answer this question using the context. Question: {question} Context: {evidence}"
        ids = np.array([self.vocab.encode(prompt).ids], dtype=np.int64)
        mask = np.ones_like(ids)
        hidden = self.encoder.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        # 贪心解码，每一步只取当前分数最大的词元。0 为起始，1 为结束。
        output = [0]
        for _ in range(48):
            logits = self.decoder.run(["logits"], {
                "input_ids": np.array([output], dtype=np.int64),
                "encoder_attention_mask": mask, "encoder_hidden_states": hidden
            })[0]
            token = int(np.argmax(logits[0, -1]))
            if token == 1:
                break
            output.append(token)
        return self.vocab.decode(output[1:], skip_special_tokens=True)


class Demo:
    def __init__(self):
        self.pipe = Pipeline(load()[0])
        with zipfile.ZipFile(ROOT / "scifact.zip") as z:
            self.titles = {r["_id"]: r["title"] for r in map(json.loads, z.open("scifact/corpus.jsonl"))}
        self.generator = Generator()
        self.router = load_router()
        self.strong = None

    @staticmethod
    def validate(question):
        if not 1 <= len(question.strip()) <= 240 or not re.search("[a-zA-Z]", question):
            raise ValueError("Enter a short English question (up to 240 characters).")

    def ask(self, question, depth=20):
        self.validate(question)
        if depth == "auto":
            hits = self.pipe.retrieve(question)
            k, gains = decide(features(question, hits), self.router)
            answer = self.answer_from_hits(question, hits, k, v2=True)
            answer.update(gains=gains, penalty=self.router["penalty"])
            return answer
        if type(depth) is not int or depth not in (10, 20, 40):
            raise ValueError("Depth must be 10, 20 or 40.")
        return self.answer_from_hits(question, self.pipe.retrieve(question), depth)

    def batch(self, questions):
        """Assign the entire batch before doing any expensive pair scoring."""
        from experiment import allocate
        if not questions or len(questions) % 3:
            raise ValueError("Provide 3, 6, 9, ... questions for an exact budget.")
        for question in questions:
            self.validate(question)
        rows = [dict(qid=str(i), **self.pipe.retrieve(q)) for i,q in enumerate(questions, 1)]
        depths = allocate(rows, "adaptive")
        return [self.answer_from_hits(q, row, k) for q,row,k in zip(questions, rows, depths)]

    def answer_from_hits(self, question, hits, depth, v2=False):
        candidates = hits["rrf"][:depth or 20]
        if v2:
            scores = []
            if depth:
                if self.strong is None:
                    self.strong = Encoder("strong")
                for i in range(0, depth, 10):
                    batch = [(question, self.pipe.docs[d]) for d in candidates[i:i+10]]
                    scores.extend(self.strong.predict(batch).tolist())
            ranked = rank_action(candidates, scores, depth, self.router["weight"])
        else:
            scores = self.pipe.score(question, candidates)
            ranked = rerank(candidates, scores, depth)
        refs = []
        for doc in ranked[:3]:
            i = candidates.index(doc)
            refs.append(dict(id=doc, title=self.titles[doc], rrf=i+1,
                             score=round(scores[i], 3) if scores else None,
                             text=self.pipe.docs[doc][:1200]))
        answer = self.generator.generate(question, refs[0]["text"])
        return dict(answer=answer, depth=depth, overlap=hits["overlap"], evidence=refs,
                    verbatim=bool(answer.strip()) and answer.casefold() in refs[0]["text"].casefold())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="?")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--auto", action="store_true", help="V2 learned depth for one question")
    group.add_argument("--depth", type=int, choices=[10,20,40])
    group.add_argument("--batch", type=argparse.FileType("r", encoding="utf-8-sig"),
                       help="Text file of 3n English questions, one per line")
    args = p.parse_args()
    if args.batch and args.question:
        p.error("Use a single question or --batch, not both")
    if args.batch:
        with args.batch as stream:
            questions = [line.strip() for line in stream if line.strip()]
        replies = Demo().batch(questions)
    else:
        questions = [args.question or EXAMPLE]
        replies = [Demo().ask(questions[0], "auto" if args.auto else args.depth or 20)]
    for q, reply in zip(questions, replies):
        print("Question:", q)
        print("Overlap:", reply["overlap"], "Depth:", reply["depth"])
        print("Unverified model answer:", reply["answer"])
        print("Input source: SciFact", reply["evidence"][0]["id"])
        print("Verbatim match in excerpt:", reply["verbatim"])
        for ref in reply["evidence"]:
            print(ref["id"], ref["title"])
        print(reply["evidence"][0]["text"])
