from pathlib import Path
import hashlib, urllib.request, re, csv
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from threadpoolctl import threadpool_limits

threadpool_limits(1)


def read(split):
    p = Path(split + ".tsv")
    if not p.exists():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/thiagorainmaker77/liar_dataset/master/"
            + p.name,
            p,
        )
    if (
        hashlib.sha256(p.read_bytes()).hexdigest()
        != dict(
            (n, h)
            for h, n in (
                s.split() for s in Path("checksums.txt").read_text().splitlines()
            )
        )[p.name]
    ):
        raise ValueError("Data changed")
    rows = [s.split("\t")[:3] for s in p.read_text().splitlines()]
    ids, labels, x = zip(*[r for r in rows if r[1] != "half-true"])
    y = np.array([int(l in ["barely-true", "false", "pants-fire"]) for l in labels])
    print(split, len(rows), len(y), sum(y))
    return ids, x, y


_, x, y = read("train")
_, v, z = read("valid")
ids, t, u = read("test")
print("exact overlap", len(set(x) & set(t)))
seen = set(x + v)
keep = [i for i, s in enumerate(t) if s not in seen]
ids, t, u = tuple(ids[i] for i in keep), tuple(t[i] for i in keep), u[keep]
print("clean test", len(t), sum(u))
w = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
c = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=4,
    max_features=5000,
    sublinear_tf=True,
)
a = LogisticRegression(max_iter=500).fit(w.fit_transform(x), y)
b = MLPClassifier(
    hidden_layer_sizes=(32,),
    random_state=42,
    max_iter=100,
    tol=0.001,
    n_iter_no_change=5,
).fit(c.fit_transform(x), y)
print(len(w.vocabulary_), len(c.vocabulary_), b.n_iter_)


def scores(s):
    return a.predict_proba(w.transform(s))[:, 1], b.predict_proba(c.transform(s))[:, 1]


def metrics(y, p):
    return np.round(
        [
            accuracy_score(y, p),
            precision_score(y, p),
            recall_score(y, p),
            f1_score(y, p),
            f1_score(y, p, average="macro"),
        ],
        4,
    )


l, n = scores(v)
grid = [0.25, 0.5, 0.75]


def macro(k):
    return f1_score(z, k * l + (1 - k) * n >= 0.5, average="macro")


for k in grid:
    print(k, macro(k))
k = max(grid, key=macro)
l, n = scores(t)
h = k * l + (1 - k) * n
for p in [np.ones(len(t)), l, n, h]:
    print(metrics(u, p >= 0.5), confusion_matrix(u, p >= 0.5))
print(
    "fixes losses",
    sum(((l >= 0.5) != u) & ((h >= 0.5) == u)),
    sum(((l >= 0.5) == u) & ((h >= 0.5) != u)),
)
with open("predictions.csv", "w") as f:
    out = csv.writer(f)
    out.writerow(
        ["id", "label", "linear", "neural", "hybrid", "top_word", "drop", "random_drop"]
    )
    rng = np.random.default_rng(42)
    drops = []
    for i, s in enumerate(t):
        spans = list(re.finditer(r"\S+", s))
        edits = [" ".join((s[: m.start()] + s[m.end() :]).split()) for m in spans]
        q, r = scores(edits)
        d = h[i] - (k * q + (1 - k) * r)
        j = np.argmax(abs(d))
        random = d[rng.integers(len(d))]
        drops.append([abs(d[j]), abs(random)])
        out.writerow([ids[i], u[i], l[i], n[i], h[i], spans[j].group(), d[j], random])
    print(np.mean(drops, axis=0))

# Serialize only numeric parameters and feature maps for the offline browser.
import json


def features(vectorizer):
    return {
        term: [i, float(vectorizer.idf_[i])]
        for term, i in (
            (term, int(idx)) for term, idx in vectorizer.vocabulary_.items()
        )
    }


model = dict(
    word=features(w),
    char=features(c),
    linear=a.coef_[0].tolist(),
    bias=a.intercept_[0],
    hidden=b.coefs_[0].tolist(),
    offsets=b.intercepts_[0].tolist(),
    output=b.coefs_[1].ravel().tolist(),
    intercept=b.intercepts_[1][0],
    weight=k,
)
Path("model.js").write_text(
    "const model = " + json.dumps(model, separators=(",", ":")) + ";\n"
)
