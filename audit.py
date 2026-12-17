import csv, numpy as np

rows = list(csv.DictReader(open("predictions.csv")))
y, l, h, d = np.array(
    [[float(r[k]) for k in ["label", "linear", "hybrid", "drop"]] for r in rows]
).T
delta = ((h >= 0.5) == y).astype(int) - ((l >= 0.5) == y).astype(int)
rng = np.random.default_rng(8)
print(
    "accuracy difference CI",
    np.quantile(
        [rng.choice(delta, len(y)).mean() for _ in range(10000)], [0.025, 0.975]
    ),
)
print("flips", sum((h >= 0.5) != (h - d >= 0.5)))
