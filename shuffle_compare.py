"""
shuffle_compare.py — 時間打亂負對照的比較（見 時間打亂_預先指定.md）
======================================================================
每個外層測試折內，把 RF / v4G / v5S 的預測轉成百分位排名（rank / n_test），
組成 Hybrid_RF_v4G 與 Hybrid_RF_v5S（與 hybrid_avg.py 相同的做法）。

比較（每個分析、每個 repeat 1–3，配對 DeLong，每個分析 6 組 Holm 校正）：
  1. Hybrid_RF_v4G vs Hybrid_RF_v5S（主要）
  2. v4G vs v5S

需要先跑 LSTM_v3.py --variant S（三個分析、--repeats 3）。
執行：python shuffle_compare.py
輸出：results_shuffle_<analysis>_oof.csv、results_shuffle_summary.csv、results_delong_shuffle.csv
"""

import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from delong_v2 import holm
from delong_v4 import paired

ANALYSES = ["primary", "no_labs", "min10"]
REPEATS = [1, 2, 3]
BASE = ["RF", "v4G", "v5S"]
HYBRIDS = {"Hybrid_RF_v4G": ("RF", "v4G"), "Hybrid_RF_v5S": ("RF", "v5S")}
PAIRS = [("Hybrid_RF_v4G", "Hybrid_RF_v5S"), ("v4G", "v5S")]


def load_wide(analysis):
    """回傳寬表：repeat、ID、fold、y 加上 RF / v4G / v5S 的機率；並檢查三者的折與標籤相同。"""
    base = pd.read_csv(f"results_baselines_v2_{analysis}_oof.csv")
    base = base[base.model == "RF"]
    cols = ["repeat", "fold", "ID", "y", "proba"]
    oof = pd.concat([base[cols].assign(model="RF"),
                     pd.read_csv(f"results_v4G_{analysis}_oof.csv")[cols].assign(model="v4G"),
                     pd.read_csv(f"results_v5S_{analysis}_oof.csv")[cols].assign(model="v5S")])
    oof = oof[oof.repeat.isin(REPEATS)]
    key = ["repeat", "ID"]
    wide = oof.pivot_table(index=key, columns="model", values="proba")
    folds = oof.pivot_table(index=key, columns="model", values="fold")
    ys = oof.pivot_table(index=key, columns="model", values="y")
    assert wide.notna().all().all(), "有病人缺少某模型的預測"
    assert set(wide.index.get_level_values("repeat")) == set(REPEATS), "repeat 不齊"
    assert (folds.nunique(axis=1) == 1).all(), "RF / v4G / v5S 的外層折不一致"
    assert (ys.nunique(axis=1) == 1).all(), "標籤不一致"
    wide = wide[BASE]
    wide["fold"] = folds.iloc[:, 0].astype(int)
    wide["y"] = ys.iloc[:, 0].astype(int)
    wide = wide.reset_index()
    pct = wide.groupby(["repeat", "fold"])[BASE].transform(
        lambda s: rankdata(s, method="average") / len(s))
    for name, (a, b) in HYBRIDS.items():
        wide[name] = (pct[a] + pct[b]) / 2
    return wide


def main():
    models = BASE + list(HYBRIDS)
    summ, tests = [], []
    for a in ANALYSES:
        wide = load_wide(a)
        wide.to_csv(f"results_shuffle_{a}_oof.csv", index=False)
        for m in models:
            aucs = [roc_auc_score(g.y, g[m]) for _, g in wide.groupby("repeat")]
            summ.append({"analysis": a, "model": m,
                         **{f"auc_r{r}": v for r, v in zip(REPEATS, aucs)},
                         "auc_mean": sum(aucs) / len(aucs)})
        rows = []
        for r, g in wide.groupby("repeat"):
            g = g.set_index("ID")
            rows += paired(g.y.values, g[models], PAIRS, {"analysis": a, "repeat": r})
        d = pd.DataFrame(rows)
        d["p_holm"] = holm(d.p.values)
        tests.append(d)
        print(f"[{a}] 病人 {wide.ID.nunique()}，IHCA {wide[wide.repeat == 1].y.sum()}")

    s = pd.DataFrame(summ)
    s.to_csv("results_shuffle_summary.csv", index=False)
    t = pd.concat(tests, ignore_index=True)
    t.to_csv("results_delong_shuffle.csv", index=False)
    print("\n各 repeat 的 pooled AUC：")
    print(s.round(3).to_string(index=False))
    cols = ["analysis", "repeat", "variant", "reference", "auc_variant", "auc_reference",
            "diff", "diff_ci_low", "diff_ci_high", "p", "p_holm"]
    print("\n配對 DeLong（每個分析內 Holm 校正）：")
    print(t[cols].round(3).to_string(index=False))
    print("\n輸出：results_shuffle_<analysis>_oof.csv、results_shuffle_summary.csv、"
          "results_delong_shuffle.csv")


if __name__ == "__main__":
    main()
