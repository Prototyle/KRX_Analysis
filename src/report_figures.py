"""보고서용 그림: 26개 변수 전체의 순위상관(묶음별 색), 지난달 vs 다음 달 변동성"""
import pandas as pd
from matplotlib.patches import Patch
from style import C, plt

OUT = "outputs"
p = pd.read_parquet("data/panel.parquet")

# (변수, 쉬운 이름, 묶음)
FEATS = [
    ("rv_d", "어제 변동성", "과거 변동성"), ("rv_w", "최근 1주 변동성", "과거 변동성"),
    ("rv_m", "지난달 변동성", "과거 변동성"), ("rv_q", "지난 3달 변동성", "과거 변동성"),
    ("rv_y", "지난 1년 변동성", "과거 변동성"), ("pk_m", "하루 최고-최저가 차이", "과거 변동성"),
    ("idio_q", "시장과 무관한 흔들림", "과거 변동성"),
    ("log_mcap", "시가총액", "종목 특성"), ("log_price", "주가 수준", "종목 특성"),
    ("kosdaq", "코스닥 여부", "종목 특성"), ("log_age", "상장 후 기간", "종목 특성"),
    ("beta", "시장 민감도(베타)", "종목 특성"), ("ret_m", "최근 1개월 상승률", "종목 특성"),
    ("ret_q", "최근 3개월 상승률", "종목 특성"), ("ret_y", "최근 12개월 상승률", "종목 특성"),
    ("skew_q", "수익률 쏠림(왜도)", "종목 특성"), ("max_m", "한 달 중 최대 상승일", "종목 특성"),
    ("min_m", "한 달 중 최대 하락일", "종목 특성"),
    ("turn_m", "회전율", "거래 특성"), ("turn_shock", "거래량 급증", "거래 특성"),
    ("log_amt_m", "거래대금", "거래 특성"), ("illiq_m", "거래 부진 정도", "거래 특성"),
    ("limit_q", "상·하한가 횟수", "거래 특성"), ("zero_vol_q", "거래 없는 날 수", "거래 특성"),
    ("mkt_rv_m", "시장 전체 변동성", "시장 환경"), ("mkt_ret_m", "시장 전체 상승률", "시장 환경"),
]
GC = {"과거 변동성": C["gray"], "종목 특성": C["blue"], "거래 특성": C["orange"], "시장 환경": C["aqua"]}

corr = p[[f[0] for f in FEATS] + ["target_rv"]].corr(method="spearman")["target_rv"].drop("target_rv")
df = pd.DataFrame(FEATS, columns=["col", "name", "group"]).set_index("col")
df["r"] = corr
df = df.sort_values("r")

fig, ax = plt.subplots(figsize=(7, 8))
ax.barh(df.name, df.r, color=[GC[g] for g in df.group], height=0.65)
for i, v in enumerate(df.r):
    ax.text(v + (0.01 if v >= 0 else -0.01), i, f"{v + 1e-9:.2f}", va="center",
            ha="left" if v >= 0 else "right", fontsize=8, color=C["text"])
ax.axvline(0, color="#999", lw=0.8)
ax.set_xlim(-0.65, 0.8)
ax.set_xlabel("다음 달 변동성과 함께 움직이는 정도 (순위상관, −1~1)")
ax.set_title("예측 변수 26개와 다음 달 변동성의 관계")
ax.grid(axis="y", visible=False)
ax.legend(handles=[Patch(color=c, label=g) for g, c in GC.items()], loc="lower right", fontsize=9)
fig.savefig(f"{OUT}/figures/r_corr_all.png"); plt.close(fig)

# 지난달 vs 다음 달 변동성
x = p.rv_m.clip(lower=0.05, upper=3); y = p.target_rv.clip(lower=0.05, upper=3)
rho = p[["rv_m", "target_rv"]].corr("spearman").iloc[0, 1]
fig, ax = plt.subplots(figsize=(5.2, 4.8))
ax.hexbin(x, y, gridsize=55, cmap="Blues", mincnt=1, bins="log", xscale="log", yscale="log")
lim = [0.08, 2.5]
ax.plot(lim, lim, color=C["orange"], lw=1.4, ls="--", label="지난달 = 다음 달")
ticks = [0.1, 0.2, 0.4, 0.8, 1.6]
ax.set_xticks(ticks, [f"{t:.0%}" for t in ticks]); ax.set_yticks(ticks, [f"{t:.0%}" for t in ticks])
ax.minorticks_off(); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("지난달 변동성 (연)"); ax.set_ylabel("다음 달 변동성 (연)")
ax.set_title(f"지난달 변동성 vs 다음 달 변동성 (순위상관 {rho:.2f})")
ax.legend(loc="upper left", fontsize=9)
fig.savefig(f"{OUT}/figures/r_persistence.png"); plt.close(fig)
print(df[["name", "group", "r"]].round(3).iloc[::-1].to_string())
print("rho", round(rho, 3), "n", len(p))
