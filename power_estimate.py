"""
power_estimate.py — 粗估需要多少 IHCA 才能偵測 hybrid 與 RF 的 AUC 差（見 時間打亂_預先指定.md）
====================================================================================
假設：AUC 差的標準誤 ∝ 1/√(IHCA 人數)，IHCA 比例與兩個模型的相關性不變。
  SE_obs 由 results_delong_hybrid.csv 的 95% CI 反推：(上限 − 下限) / (2 × 1.96)
  需要的 IHCA 數 = n_ihca × ((z_{α/2} + z_β) × SE_obs / δ)²，α = 0.05 雙尾、檢定力 80%
不含 Holm 校正（校正後需要更多），只是數量級的估計。

執行：python power_estimate.py
輸出：results_power_estimate.csv
"""

import pandas as pd
from scipy.stats import norm

DELTAS = [0.02, 0.03, 0.05]
Z = norm.ppf(1 - 0.05 / 2) + norm.ppf(0.80)


def main():
    d = pd.read_csv("results_delong_hybrid.csv")
    d["se"] = (d.diff_ci_high - d.diff_ci_low) / (2 * 1.96)
    g = (d.groupby(["analysis", "variant", "reference"], sort=False)
         .agg(n_patients=("n_patients", "first"), n_ihca=("n_ihca", "first"),
              se_mean=("se", "mean"), diff_mean=("diff", "mean")).reset_index())
    for delta in DELTAS:
        k = (Z * g.se_mean / delta) ** 2
        g[f"ihca_needed_d{delta}"] = (g.n_ihca * k).round().astype(int)
        g[f"patients_needed_d{delta}"] = (g.n_patients * k).round().astype(int)
    g.to_csv("results_power_estimate.csv", index=False)
    print("達到 80% 檢定力（α = 0.05 雙尾，不含 Holm）大約需要的 IHCA 人數／總人數：")
    print(g.round(4).to_string(index=False))
    print("\n輸出：results_power_estimate.csv")


if __name__ == "__main__":
    main()
