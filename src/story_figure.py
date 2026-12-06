"""서론용 그림: 2025.12~2026.11 메모리 반도체 대표 종목 주가(2025년 말=100)와 2026년 7월 급락"""
import os, sys; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import C
d = pd.read_parquet("../marcap/data/marcap-2026.parquet", columns=["Date", "Code", "Close"])
d0 = pd.read_parquet("../marcap/data/marcap-2025.parquet", columns=["Date", "Code", "Close"])
d = pd.concat([d0, d]); d["Date"] = pd.to_datetime(d["Date"])
d = d[d.Date >= "2025-12-01"]
fig, ax = plt.subplots(figsize=(9, 3.9))
for code, name, col in [("000660", "SK하이닉스", C["blue"]), ("005930", "삼성전자", C["orange"])]:
    x = d[d.Code == code].set_index("Date").Close.sort_index()
    base = x.loc[:"2025-12-31"].iloc[-1]; idx = x / base * 100
    ax.plot(idx.index, idx.values, color=col, label=name)
    pk = idx.loc["2026-06"].idxmax(); tr = idx.loc[pk:"2026-08-31"].idxmin()
    ax.annotate(f"{idx[pk]:.0f}", (pk, idx[pk]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=C["text"])
    ax.annotate(f"{idx[tr]:.0f} ({idx[tr]/idx[pk]-1:.0%})", (tr, idx[tr]), xytext=(4, -14), textcoords="offset points", fontsize=8, color=C["text"])
m = pd.read_parquet("data/panel_market.parquet").mkt_ret; m.index = pd.to_datetime(m.index)
mi = np.exp(m.loc["2026-01-01":].cumsum()) * 100
ax.plot(mi.index, mi.values, color=C["gray"], lw=1.4, label="시장 전체(시총 상위 500 가중)")
ax.axvspan(pd.Timestamp("2026-07-01"), pd.Timestamp("2026-07-31"), color="#000", alpha=0.06, lw=0)
ax.text(pd.Timestamp("2026-07-16"), ax.get_ylim()[1] * 0.78, "2026년 7월", ha="center", fontsize=8, color=C["text2"])
ax.axhline(100, color="#bbb", lw=0.8)
ax.set_ylabel("주가 지수 (2025년 말 = 100)")
ax.set_title("AI 메모리 반도체 랠리와 2026년 7월 급락")
ax.legend(fontsize=8, loc="upper left")
fig.savefig("outputs/figures/fig_story_memory.png"); plt.close(fig)
