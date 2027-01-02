"""Group SciFact claims by identical text or any shared positive document."""
from hashlib import sha256
from collections import defaultdict

from baseline import load
from experiment import EXCLUDED_TRAIN


def partition(queries, train, dev):
    ids = sorted(train.keys() - EXCLUDED_TRAIN)
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owners = {}
    for i in ids:
        for key in ["text:" + queries[i], *("doc:" + doc for doc in train[i])]:
            a, b = find(i), find(owners.setdefault(key, i))
            parent[max(a, b)] = min(a, b)

    groups = defaultdict(list)
    for i in ids:
        groups[find(i)].append(i)
    out = {s: {} for s in ("train", "dev", "holdout", "excluded")}
    for group, members in groups.items():
        if set(members).intersection(dev):
            for i in members:
                out["dev" if i in dev else "excluded"][i] = group
        else:
            digest = sha256(("v2:" + group).encode()).hexdigest()
            split = "holdout" if int(digest, 16) % 3 == 0 else "train"
            out[split].update(dict.fromkeys(members, group))
    return {s: dict(sorted(mapping.items())) for s, mapping in out.items()}


if __name__ == "__main__":
    _, queries, train, dev = load()
    for name, mapping in partition(queries, train, dev).items():
        print(name, len(mapping), "queries in", len(set(mapping.values())), "groups")
