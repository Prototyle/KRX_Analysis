"""결론용 그림(서론과 수미상관): SK하이닉스 주가와 6월 말 모델이 예측한 7월 흔들림 범위"""
import os, sys; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import C
d = pd.read_parquet("../marcap/data/marcap-2026.parquet", columns=["Date", "Code", "Close"])
x = d[d.Code == "000660"].set_index("Date").Close.sort_index(); x.index = pd.to_datetime(x.index)
x = x.loc["2026-03-01":"2026-09-30"] / 10000   # 만원 단위
pr = pd.read_parquet("outputs/test_predictions.parquet")
r = pr[(pr.date == "2026-06-30") & (pr.code == "000660")].iloc[0]
vol = float(np.exp(r["하이브리드(HAR 수준+LGBM 상대)"]))
m = vol * np.sqrt(21 / 252)
p0 = x.loc[:"2026-06-30"].iloc[-1]
t0, t1 = pd.Timestamp("2026-06-30"), pd.Timestamp("2026-07-31")
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.fill_between([t0, t1], p0 * (1 - 2 * m), p0 * (1 + 2 * m), color=C["blue"], alpha=0.08, lw=0)
ax.fill_between([t0, t1], p0 * (1 - m), p0 * (1 + m), color=C["blue"], alpha=0.18, lw=0)
ax.plot(x.index, x.values, color=C["text"], lw=1.8)
ax.scatter([t0], [p0], color=C["blue"], zorder=5, s=30)
ax.annotate(f"6월 말 기준 예측\n7월 변동성 {vol:.0%}\n→ 한 달 ±{m:.0%} 정도 움직일 수 있음", (t0, p0), xytext=(-175, 10), textcoords="offset points",
            fontsize=9, color=C["blue"], arrowprops=dict(arrowstyle="-", color=C["blue"]))
lo_t = x.loc["2026-07"].idxmin(); lo = x[lo_t]
ax.annotate(f"실제 7월 최저 {lo/p0-1:.0%}\n(예측 범위의 2배보다 큼)", (lo_t, lo), xytext=(30, -40), textcoords="offset points",
            fontsize=9, color=C["orange"], arrowprops=dict(arrowstyle="-", color=C["orange"]))
ax.text(t0 + (t1 - t0) / 2, p0 * (1 + m) + 5, f"±{m:.0%}", ha="center", fontsize=8, color=C["blue"])
ax.text(t0 + (t1 - t0) / 2, p0 * (1 + 2 * m) + 5, f"±{2*m:.0%}", ha="center", fontsize=8, color=C["blue"])
ax.set_ylabel("SK하이닉스 주가 (만원)")
ax.set_title("SK하이닉스: 6월 말 기준 하이브리드 예측 vs 실제 7월")
ax.grid(axis="x", visible=False)
fig.savefig("outputs/figures/s_closing_hynix.png"); plt.close(fig)
print(vol, m, p0)
