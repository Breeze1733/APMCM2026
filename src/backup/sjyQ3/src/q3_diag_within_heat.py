"""Exploratory within-heat CO fits on alternating blocks of ten retained rows."""

import json

import numpy as np

from q3_data import RESULTS, atomic_path
from q3_features import RANK, load_fold


def between_heat_share(rows):
    scores = np.vstack([row.S[:, :RANK] for row in rows.values()])
    ids = np.concatenate([[att] * len(row.S) for att, row in rows.items()])
    total = scores.var(0)
    means = np.array([[scores[ids == att, k].mean() for k in range(RANK)] for att in rows])
    between = []
    for k in range(RANK):
        contributions = [(ids == att).mean() * (means[i, k] - scores[:, k].mean()) ** 2
                         for i, att in enumerate(rows)]
        between.append(np.mean(contributions) * len(rows))
    return np.array(between) / total


def within_heat_r2(row, name):
    use = row.target["has_train_label"] | row.target["has_primary_truth"]
    y = row.target["curve_CO"][use]
    features = row.matrix(name)[use]
    valid = np.isfinite(y)
    features, y = features[valid], y[valid]
    train = np.arange(len(y)) % 20 < 10
    mean, sd = features[train].mean(0), features[train].std(0) + 1e-12
    design = np.c_[np.ones(len(y)), (features - mean) / sd]
    penalty = np.diag([0] + [1.0] * features.shape[1])
    weights = np.linalg.solve(design[train].T @ design[train] + penalty, design[train].T @ y[train])
    truth, pred = y[~train], design[~train] @ weights
    return 1 - ((truth - pred) ** 2).sum() / ((truth - truth.mean()) ** 2).sum()


def main():
    rows = load_fold(1)
    share = between_heat_share(rows)
    print("between-heat variance share per score:", np.round(share, 2))
    result = dict(label="post-hoc exploratory diagnostic (fold 1 projector); main table unchanged",
                  between_heat_variance_share=share.round(4).tolist(), within_heat={})
    for name in ["S", "O", "SO"]:
        scores = [within_heat_r2(row, name) for row in rows.values()]
        print(name, "within-heat interleaved-block R2 (CO):", np.round(scores, 2))
        result["within_heat"][name] = np.round(scores, 4).tolist()
    result["within_heat_design"] = (
        "per heat, retained rows with a Q2 curve label; alternating blocks of 10 consecutive retained rows "
        "(train even blocks, test odd blocks); ridge alpha=1 with intercept; target = Q2 CO curve at due time; "
        "R2 on test blocks")
    with atomic_path(RESULTS / "exploratory/diag_within_heat.json") as tmp:
        tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
