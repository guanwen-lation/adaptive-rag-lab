"""Package reference metrics and ranking traces for an offline, file:// compatible site."""
import csv
import json
from pathlib import Path

from baseline import ROOT


def build(folder):
    data = {}
    for name in ("dev", "test"):
        stats = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        cases = {}
        for row in rows:
            q = row["qid"]
            entry = cases.setdefault(q, {"o":int(row["overlap"])})
            if row["method"] == "adaptive":
                entry["k"] = int(row["depth"])
            if row["method"] in ("rrf", "fixed10", "fixed20", "fixed40", "adaptive"):
                entry[row["method"]] = [int(row["first"]) if row["first"] else None,
                                        round(float(row["ndcg"]), 6)]
        if len(cases) != stats["n"]:
            raise ValueError("Incomplete results")
        data[name] = dict(stats=stats, cases=cases)
    return "const STUDY = " + json.dumps(data, separators=(",",":")) + ";\n"


if __name__ == "__main__":
    (ROOT / "docs/data.js").write_text(build(ROOT / "results"), encoding="utf-8")
