"""서론용 그림: 지난달→다음 달, 수익률은 안 이어지고 변동성은 이어진다"""
import os, sys; sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
from style import C, plt

p = pd.read_parquet("data/panel.parquet").sort_values(["code", "date"])
p["dm"] = p.date.dt.to_period("M")
g = p.groupby("code")
p["ret_next"] = g.ret_m.shift(-1)
q = p[g.dm.shift(-1) == p.dm + 1]
r_ret = q[["ret_m", "ret_next"]].corr("spearman").iloc[0, 1]
r_vol = q[["rv_m", "target_rv"]].corr("spearman").iloc[0, 1]

fig, axs = plt.subplots(1, 2, figsize=(8, 4))
w = q[(q.ret_m.abs() < 0.45) & (q.ret_next.abs() < 0.45)]
axs[0].hexbin(w.ret_m * 100, w.ret_next * 100, gridsize=45, cmap="Greys", mincnt=1, bins="log")
axs[0].set_xlabel("지난달 수익률 (%)"); axs[0].set_ylabel("다음 달 수익률 (%)")
axs[0].set_title(f"수익률: 상관 {r_ret:+.2f}\n→ 지난달로 다음 달을 알 수 없음", fontsize=11)
v = q[q.rv_m.between(0.08, 2.5) & q.target_rv.between(0.08, 2.5)]
axs[1].hexbin(v.rv_m, v.target_rv, gridsize=45, cmap="Blues", mincnt=1,
              bins="log", xscale="log", yscale="log")
t = [0.1, 0.2, 0.4, 0.8, 1.6]
for f in (axs[1].set_xticks, axs[1].set_yticks):
    f(t, [f"{v:.0%}" for v in t])
axs[1].minorticks_off(); axs[1].set_xlim(0.08, 2.5); axs[1].set_ylim(0.08, 2.5)
axs[1].plot([0.08, 2.5], [0.08, 2.5], color=C["orange"], lw=1.2, ls="--")
axs[1].set_xlabel("지난달 변동성"); axs[1].set_ylabel("다음 달 변동성")
axs[1].set_title(f"변동성: 상관 {r_vol:.2f}\n→ 지난달이 다음 달로 이어짐", fontsize=11)
fig.tight_layout()
fig.savefig("outputs/figures/fig_why_vol.png"); plt.close(fig)
print(round(r_ret, 3), round(r_vol, 3), len(q))
