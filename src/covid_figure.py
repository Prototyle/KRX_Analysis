"""서론용 그림: 코로나19 시기(2020) 과열 종목 주가와 시장 전체 (2019년 말=100)"""
import os, sys; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from style import C, plt

d = pd.concat([pd.read_parquet(f"../marcap/data/marcap-{y}.parquet", columns=["Date", "Code", "Close"])
               for y in (2019, 2020, 2021)])
d["Date"] = pd.to_datetime(d["Date"])
d = d[(d.Date >= "2019-12-01") & (d.Date <= "2021-06-30")]
fig, ax = plt.subplots(figsize=(9, 3.9))
for code, name, col in [("019170", "신풍제약 (치료제 기대)", C["orange"]), ("096530", "씨젠 (진단키트)", C["blue"])]:
    x = d[d.Code == code].set_index("Date").Close.sort_index()
    idx = x / x.loc[:"2019-12-31"].iloc[-1] * 100
    ax.plot(idx.index, idx.values, color=col, label=name)
    pk = idx.idxmax(); tr = idx.loc[pk:].min()
    ax.annotate(f"{idx[pk]:,.0f}", (pk, idx[pk]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=C["text"])
    ax.annotate(f"고점 대비 {tr / idx[pk] - 1:.0%}", (idx.loc[pk:].idxmin(), tr), xytext=(0, -14),
                textcoords="offset points", fontsize=8.5, color=col, ha="center", fontweight="bold")
m = pd.read_parquet("data/panel_market.parquet").mkt_ret; m.index = pd.to_datetime(m.index)
mi = np.exp(m.loc["2020-01-01":"2021-06-30"].cumsum()) * 100
ax.plot(mi.index, mi.values, color=C["gray"], lw=1.4, label="시장 전체(시총 상위 500 가중)")
ax.axvspan(pd.Timestamp("2020-02-20"), pd.Timestamp("2020-03-31"), color="#000", alpha=0.06, lw=0)
ax.set_yscale("log")
t = [50, 100, 200, 500, 1000, 2000]
ax.yaxis.set_major_locator(FixedLocator(t)); ax.yaxis.set_major_formatter(FixedFormatter([str(v) for v in t]))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_ylim(40, 3600)
ax.text(pd.Timestamp("2020-03-11"), 46, "2020년 3월\n코로나 폭락", ha="center", fontsize=8, color=C["text2"])
ax.axhline(100, color="#bbb", lw=0.8)
ax.set_ylabel("주가 지수 (2019년 말 = 100, 로그 눈금)")
ax.set_title("코로나19 시기의 과열 종목과 급락")
ax.legend(fontsize=8, loc="upper left")
fig.savefig("outputs/figures/fig_story_covid.png"); plt.close(fig)
