"""변동성 설명용 그림: 같은 기간 잔잔한 종목(KT&G) vs 크게 흔들린 종목(SK하이닉스)의 일별 등락률"""
import os, sys; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import C
d = pd.read_parquet("../marcap/data/marcap-2026.parquet", columns=["Date", "Code", "ChangesRatio", "Volume"])
d["Date"] = pd.to_datetime(d["Date"]); d = d[(d.Date < "2026-07-01") & (d.Volume > 0)]
fig, axs = plt.subplots(2, 1, figsize=(8.4, 4.6), sharex=True, sharey=True)
for ax, (code, name, col) in zip(axs, [("033780", "KT&G", C["gray"]), ("000660", "SK하이닉스", C["blue"])]):
    x = d[d.Code == code].set_index("Date").ChangesRatio.sort_index()
    vol = np.log1p(x / 100).std() * np.sqrt(252)
    sd = x.std()
    ax.axhspan(-sd, sd, color=col, alpha=0.12, lw=0)
    ax.bar(x.index, x.values, width=0.8, color=col)
    ax.axhline(0, color="#999", lw=0.6)
    ax.text(0.01, 0.9, f"{name}   연 변동성 {vol:.0%}  ·  하루 흔한 움직임 ±{sd:.1f}%", transform=ax.transAxes,
            fontsize=10, fontweight="bold", color=C["text"], va="top")
    ax.set_ylabel("일별 등락률 (%)")
    ax.grid(axis="x", visible=False)
axs[0].set_ylim(-17, 17)
fig.suptitle("변동성 = 흔들림의 크기 (2026년 1~6월 일별 등락률)", fontsize=12, fontweight="bold", color=C["text"])
fig.tight_layout()
fig.savefig("outputs/figures/fig_vol_explain.png"); plt.close(fig)
