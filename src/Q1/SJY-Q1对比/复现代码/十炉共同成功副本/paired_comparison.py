"""Compare identical successful copies, preserving equal weights for scenarios and heats."""
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    out = Path(__file__).resolve().parent
    runs = pd.read_csv(out.parent / "注入统计/360副本评分.csv")
    matrix = runs.pivot(index=["heat", "scenario", "repeat"], columns="method", values="mae")
    methods = ["本组", "CYN", "HYX"]
    paired = matrix[[*methods, "B0"]].dropna()
    sizes = paired.groupby(level=["heat", "scenario"]).size()
    assert len(matrix) == 360 and len(paired) == 358 and len(sizes) == 120
    assert sorted(sizes[sizes < 3].items()) == [((5, 3), 2), ((5, 8), 2)]
    heats = paired.groupby(level=["heat", "scenario"]).mean().groupby(level="heat").mean()
    counts = paired.groupby(level="heat").size()
    scores = heats.copy()
    scores.loc["十炉等权"] = heats.mean()
    scores["共同副本数"] = [*counts, counts.sum()]
    scores.to_csv(out / "逐炉盲修复MAE.csv", encoding="utf-8-sig", index_label="附件")

    rng = np.random.default_rng(261126)
    draws = rng.integers(0, 10, (10000, 10))
    full_b0 = matrix.B0.groupby(level=["heat","scenario"]).mean().groupby(level="heat").mean()
    delta = full_b0.mean() * .01  # Keep the original protocol's practical tolerance.
    plt.rcParams.update({"font.family":"Microsoft YaHei", "axes.unicode_minus":False})
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    ax.axvspan(-delta, delta, color="#deeceb")
    ax.axvline(0, color="#63827d", lw=.8)
    rows = []
    for i,(a,b) in enumerate(combinations(methods,2)):
        diff = (heats[a]-heats[b]).to_numpy()
        lo, hi = np.quantile(diff[draws].mean(axis=1), [.00833, .99167])
        rows.append(dict(前者=a, 后者=b, 十炉平均差=diff.mean(), 调整区间下界=lo, 调整区间上界=hi))
        ax.scatter(diff, i+np.linspace(-.12,.12,10), color="#65959a", s=24)
        ax.plot([lo,hi],[i,i], color="#183f56", lw=3)
        ax.scatter(diff.mean(),i,marker="D",s=42,color="#183f56")
    pd.DataFrame(rows).to_csv(out / "十炉配对差.csv", index=False, encoding="utf-8-sig")
    ax.set_yticks(range(3), [f"{r['前者']} − {r['后者']}" for r in rows])
    ax.invert_yaxis()
    ax.spines[["right","top"]].set_visible(False)
    ax.set_title("十炉共同成功的 358 个副本 · 每行十个炉内差值")
    ax.set_xlabel("盲修复 MAE 差（计数），负值有利于前者\n菱形为十炉均值，线段为配对调整区间，阴影为原协议实务容差")
    fig.savefig(out / "十炉配对差值.png", dpi=160)
    plt.close(fig)
    print(scores.to_string())


if __name__ == "__main__":
    main()
