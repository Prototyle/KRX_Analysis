"""2단계: 탐색적 데이터 분석(EDA) - 기술통계, 상관계수, 시각화"""
import os, sys; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from style import C

OUT = "outputs"
p = pd.read_parquet("data/panel.parquet")

LABEL = {
    "target_rv": "타깃: 향후 21일 RV", "rv_d": "1일 변동성", "rv_w": "5일 RV", "rv_m": "21일 RV",
    "rv_q": "63일 RV", "rv_y": "252일 RV", "pk_m": "Parkinson 범위변동성", "idio_q": "고유변동성",
    "beta": "시장 베타", "ret_m": "1개월 수익률", "ret_q": "3개월 수익률", "ret_y": "12개월 수익률",
    "max_m": "월중 최대 일수익률", "min_m": "월중 최소 일수익률", "skew_q": "수익률 왜도",
    "log_mcap": "log 시가총액", "log_price": "log 주가", "turn_m": "log 회전율",
    "turn_shock": "거래량 급증도", "log_amt_m": "log 거래대금", "illiq_m": "log Amihud 비유동성",
    "limit_q": "상·하한가 횟수(3개월)", "zero_vol_q": "거래정지일수(3개월)", "kosdaq": "코스닥 여부",
    "log_age": "log 상장경과일", "mkt_rv_m": "시장 21일 RV", "mkt_ret_m": "시장 1개월 수익률",
}
cols = [c for c in LABEL]

# 1) 기술통계
desc = p[cols].describe(percentiles=[.25, .5, .75]).T
desc.index = [LABEL[c] for c in desc.index]
desc.round(4).to_csv(f"{OUT}/table_descriptive.csv", encoding="utf-8-sig")

print("관측치:", len(p), "종목수:", p.code.nunique(), "월수:", p.date.nunique())
print("코스닥 비중:", p.kosdaq.mean().round(3))

# 2) 타깃과의 Spearman 상관
corr = p[cols].corr(method="spearman")["target_rv"].drop("target_rv").sort_values()
corr.rename(index=LABEL).round(3).to_csv(f"{OUT}/table_corr_target.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(6.4, 7))
colors = [C["blue"] if v > 0 else C["orange"] for v in corr.values]
ax.barh([LABEL[c] for c in corr.index], corr.values, color=colors, height=0.6)
ax.axvline(0, color="#999", lw=0.8)
ax.set_xlabel("Spearman 상관계수 (타깃: 향후 21일 실현변동성)")
ax.set_title("피처와 미래 변동성의 순위상관")
ax.grid(axis="y", visible=False)
fig.savefig(f"{OUT}/figures/fig_corr_target.png"); plt.close(fig)

# 3) 상관 히트맵 (주요 변수)
key = ["target_rv", "rv_m", "rv_q", "pk_m", "idio_q", "max_m", "turn_m", "turn_shock",
       "illiq_m", "log_mcap", "beta", "ret_q", "mkt_rv_m"]
cm = p[key].corr(method="spearman")
fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(key)), [LABEL[k] for k in key], rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(key)), [LABEL[k] for k in key], fontsize=8)
for i in range(len(key)):
    for j in range(len(key)):
        ax.text(j, i, f"{cm.values[i,j]:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if abs(cm.values[i, j]) > 0.6 else "#333")
ax.grid(False); fig.colorbar(im, shrink=0.75)
ax.set_title("주요 변수 간 Spearman 상관")
fig.savefig(f"{OUT}/figures/fig_corr_heatmap.png"); plt.close(fig)

# 4) 시간에 따른 변동성 (월별 횡단면 중앙값 vs 시장)
ts = p.groupby("date").agg(stock_rv=("target_rv", "median"), q25=("target_rv", lambda x: x.quantile(.25)),
                           q75=("target_rv", lambda x: x.quantile(.75)))
mk = pd.read_parquet("data/panel_market.parquet").mkt_ret
mrv = (mk.rolling(21).std() * np.sqrt(252)).shift(-21).reindex(ts.index)
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.fill_between(ts.index, ts.q25, ts.q75, color=C["blue"], alpha=0.15, lw=0, label="개별종목 RV 25~75%")
ax.plot(ts.index, ts.stock_rv, color=C["blue"], label="개별종목 RV 중앙값")
ax.plot(ts.index, mrv, color=C["orange"], label="시장(시총가중) RV")
for x, t in [("2020-03-31", "코로나19"), ("2026-07-31", "2026.7 반도체 급락")]:
    ax.annotate(t, (pd.Timestamp(x), 0.05), fontsize=8, color=C["text2"], ha="center")
ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-31"), color="#000", alpha=0.04, lw=0)
ax.axvspan(pd.Timestamp("2024-01-01"), ts.index.max(), color="#000", alpha=0.08, lw=0)
ax.text(pd.Timestamp("2023-01-01"), ax.get_ylim()[1]*0.93, "검증", ha="center", fontsize=8, color=C["text2"])
ax.text(pd.Timestamp("2025-05-01"), ax.get_ylim()[1]*0.93, "테스트", ha="center", fontsize=8, color=C["text2"])
ax.set_ylabel("연율화 실현변동성"); ax.set_title("월별 향후 21일 실현변동성 추이 (2017~2026)")
ax.legend(loc="upper left", fontsize=8)
fig.savefig(f"{OUT}/figures/fig_rv_timeseries.png"); plt.close(fig)

# 5) 타깃 분포 (원값 vs 로그)
fig, axs = plt.subplots(1, 2, figsize=(8, 3))
axs[0].hist(p.target_rv.clip(upper=2), bins=80, color=C["blue"])
axs[0].set_title("RV (원값)"); axs[0].set_xlabel("연율화 RV")
axs[1].hist(np.log(p.target_rv), bins=80, color=C["blue"])
axs[1].set_title("log RV (모델 타깃)"); axs[1].set_xlabel("log RV")
for a in axs: a.grid(axis="x", visible=False)
fig.savefig(f"{OUT}/figures/fig_target_dist.png"); plt.close(fig)

# 6) 변동성 지속성: 과거 21일 RV vs 미래 21일 RV
fig, ax = plt.subplots(figsize=(4.8, 4.2))
hb = ax.hexbin(np.log(p.rv_m.clip(lower=0.02)), np.log(p.target_rv), gridsize=60, cmap="Blues", mincnt=1, bins="log")
lim = [-3, 1.2]; ax.plot(lim, lim, color=C["orange"], lw=1.2, ls="--")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("log 과거 21일 RV"); ax.set_ylabel("log 향후 21일 RV")
ax.set_title(f"변동성 지속성 (Spearman ρ={p[['rv_m','target_rv']].corr('spearman').iloc[0,1]:.2f})")
fig.savefig(f"{OUT}/figures/fig_persistence.png"); plt.close(fig)
print(corr.rename(index=LABEL).round(3).tail(8))
print(corr.rename(index=LABEL).round(3).head(5))
