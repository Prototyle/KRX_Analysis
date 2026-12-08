"""발표용 그림: 데이터 구성, 정보-변동성 관계, 타깃 분포, 기간 분할, 월별 예측 비교, 하이브리드 예시, 쉬운 SHAP"""
import os, sys; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import lightgbm as lgb, shap
from style import C

OUT = "outputs/figures"
p = pd.read_parquet("data/panel.parquet")
pr = pd.read_parquet("outputs/test_predictions.parquet")
HYB = "하이브리드(HAR 수준+LGBM 상대)"

# 1) 데이터 구성: 연도별 관측치 (코스피/코스닥)
cnt = p.assign(y=p.date.dt.year, m=np.where(p.kosdaq == 1, "코스닥", "코스피")).groupby(["y", "m"]).size().unstack()
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(cnt.index, cnt["코스피"], color=C["blue"], label="코스피", width=0.7)
ax.bar(cnt.index, cnt["코스닥"], bottom=cnt["코스피"], color=C["orange"], label="코스닥", width=0.7)
ax.set_title("해마다 약 6,000건 (매달 500개 회사)"); ax.set_ylabel("회사 × 월 건수")
ax.set_xticks(cnt.index, [f"'{str(y)[2:]}" for y in cnt.index]); ax.legend(fontsize=9, loc="lower right")
ax.grid(axis="x", visible=False)
fig.savefig(f"{OUT}/s_data_counts.png"); plt.close(fig)

# 2) 정보와 다음 달 변동성의 관계 (순위상관 상위)
items = [("rv_q", "지난 3달 변동성", "v"), ("pk_m", "하루 최고-최저가 차이", "v"), ("rv_m", "지난달 변동성", "v"),
         ("turn_m", "거래 활발함 (회전율)", "t"), ("max_m", "한 달 중 최대 상승일", "c"), ("rv_d", "어제 변동성", "v"),
         ("kosdaq", "코스닥 여부", "c"), ("ret_q", "최근 3개월 상승률", "c"), ("turn_shock", "거래 급증", "t"),
         ("log_mcap", "회사 크기 (시가총액)", "c")]
cr = p[[k for k, _, _ in items] + ["target_rv"]].corr("spearman")["target_rv"]
gc = {"v": C["gray"], "c": C["blue"], "t": C["orange"]}
fig, ax = plt.subplots(figsize=(6, 3.9))
items = sorted(items, key=lambda t: cr[t[0]], reverse=True)
vals = [cr[k] for k, _, _ in items][::-1]
ax.barh([n for _, n, _ in items][::-1], vals, color=[gc[g] for _, _, g in items][::-1], height=0.62)
for i, v in enumerate(vals):
    ax.text(v + (0.01 if v >= 0 else -0.01), i, f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
ax.axvline(0, color="#999", lw=0.8); ax.set_xlim(-0.1, 0.8)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C["gray"], label="과거 변동성"), Patch(color=C["blue"], label="회사 특징"),
                   Patch(color=C["orange"], label="거래 특징")], fontsize=8, loc="lower right")
ax.set_title("26개 정보 중 다음 달 변동성과 관련이 큰 것"); ax.set_xlabel("함께 움직이는 정도 (순위상관, 1이 최대)")
ax.grid(axis="y", visible=False)
fig.savefig(f"{OUT}/s_info_corr.png"); plt.close(fig)

# 3) 맞히려는 것: 다음 달 변동성 분포
v = p.target_rv * 100
med, q70 = v.median(), v.quantile(0.7)
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.hist(v.clip(upper=150), bins=60, color=C["blue"], alpha=0.85)
ax.axvline(med, color=C["text"], lw=1.2, ls="--"); ax.axvline(q70, color=C["orange"], lw=1.6)
ax.text(med + 2, ax.get_ylim()[1] * 0.92, f"보통 {med:.0f}%", fontsize=9, color=C["text"])
ax.text(q70 + 2, ax.get_ylim()[1] * 0.78, f"상위 30% 경계 {q70:.0f}%\n→ '고변동성'", fontsize=9, color=C["orange"])
ax.set_title("다음 달 변동성은 대부분 20~60%"); ax.set_xlabel("다음 달 연 변동성 (%)"); ax.set_ylabel("건수")
ax.grid(axis="x", visible=False)
fig.savefig(f"{OUT}/s_target_hist.png"); plt.close(fig)

# 4) 기간 분할 타임라인 (월별 변동성 위에 학습/검증/테스트)
ts = p.groupby("date").target_rv.median() * 100
fig, ax = plt.subplots(figsize=(10, 3.6))
bands = [("2017-01-01", "2021-12-31", "학습  2017–2021\n29,985건", C["blue"]),
         ("2022-01-01", "2023-12-31", "검증  2022–2023\n11,994건", C["yellow"]),
         ("2024-01-01", "2026-10-31", "테스트  2024–2026.10\n16,989건", C["orange"])]
for a, b, lab, col in bands:
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=col, alpha=0.13, lw=0)
    ax.text(pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2, 118, lab, ha="center", va="top", fontsize=10,
            color=C["text"], fontweight="bold")
ax.plot(ts.index, ts.values, color=C["text"], lw=1.6)
ax.annotate("코로나19", (pd.Timestamp("2020-02-28"), ts.loc["2020-02"].iloc[0]), xytext=(30, -25), textcoords="offset points",
            fontsize=9, color=C["text2"], arrowprops=dict(arrowstyle="-", color="#999"))
ax.annotate("2026 폭락장", (ts.loc["2026"].idxmax(), ts.loc["2026"].max()), xytext=(-95, -4), textcoords="offset points",
            fontsize=9, color=C["text2"], arrowprops=dict(arrowstyle="-", color="#999"))
ax.set_ylim(0, 120); ax.set_ylabel("다음 달 변동성 중앙값 (%)")
ax.set_title("데이터 기간 나누기: 학습 · 검증 · 테스트")
ax.grid(axis="x", visible=False)
fig.savefig(f"{OUT}/s_split_timeline.png"); plt.close(fig)

# 5) 월별 예측 vs 실제 (테스트 구간, 종목 평균, 6개 모델)
HYB = "하이브리드(HAR 수준+LGBM 상대)"
LINES = [("Naive(과거 21일 RV)", "Naive", C["gray"], 1.2, ":"), ("HAR 회귀", "HAR (통계)", C["orange"], 1.8, "-"),
         ("선형회귀(전체 피처)", "선형회귀", C["yellow"], 1.2, "-"), ("Random Forest", "Random Forest", C["aqua"], 1.2, "-"),
         ("LightGBM", "LightGBM", C["violet"], 1.8, "-"), (HYB, "하이브리드(제안)", C["blue"], 2.0, "--")]
g = pr.groupby("date")[["y"] + [k for k, *_ in LINES]].mean()
g = np.exp(g) * 100
g.index = (g.index.to_period("M") + 1).to_timestamp()   # 예측 대상 월로 표시
for lines, fname, title in [
        (LINES[:-1], "s_monthly_pred_base.png", "2026년: 실제 변동성은 치솟았는데, 기존 모델 예측은 따라가지 못했다"),
        (LINES, "s_monthly_pred.png", "하이브리드를 더하면: 2026년에도 HAR 수준까지 따라간다")]:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(g.index, g.y, color=C["text"], lw=2.6, label="실제")
    for k, lab, c, lw, ls in lines:
        ax.plot(g.index, g[k], color=c, lw=lw, ls=ls, label=lab)
    pk = g.loc["2026"]["LightGBM"].idxmax()
    ax.annotate(f"LightGBM 예측 최고 {g.loc['2026']['LightGBM'].max():.0f}%", (pk, g["LightGBM"][pk]), xytext=(-60, -80),
                textcoords="offset points", fontsize=9, color=C["violet"], arrowprops=dict(arrowstyle="-", color=C["violet"]))
    ax.axvspan(pd.Timestamp("2026-01-01"), g.index.max() + pd.offsets.MonthEnd(0), color="#000", alpha=0.05, lw=0)
    ax.set_ylabel("종목 평균 변동성 (%)"); ax.legend(fontsize=8.5, loc="upper left", ncol=4)
    ax.set_title(title); ax.grid(axis="x", visible=False)
    fig.savefig(f"{OUT}/{fname}"); plt.close(fig)

# 6) 하이브리드 예시: 2026-06-30 SK하이닉스
q = pr[pr.date == "2026-06-30"]; lv = q["HAR 회귀"].mean()
rows = []
for code, name in [("005930", "삼성전자"), ("000660", "SK하이닉스")]:
    r = q[q.code == code].iloc[0]
    rows.append((name, np.exp(lv) * 100, np.exp(r[HYB] - lv), np.exp(r[HYB]) * 100, np.exp(r["y"]) * 100))
fig, ax = plt.subplots(figsize=(7.2, 3.6))
x = np.arange(len(rows)); w = 0.26
for i, (name, lvl, mult, fin, act) in enumerate(rows):
    ax.bar(i - w, lvl, w * 0.9, color=C["orange"]); ax.text(i - w, lvl + 2, f"{lvl:.0f}%", ha="center", fontsize=9)
    ax.bar(i, fin, w * 0.9, color=C["blue"]); ax.text(i, fin + 2, f"{fin:.0f}%\n(×{mult:.2f})", ha="center", fontsize=9)
    ax.bar(i + w, act, w * 0.9, color=C["gray"]); ax.text(i + w, act + 2, f"{act:.0f}%", ha="center", fontsize=9)
ax.set_xticks(x, [r[0] for r in rows])
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C["orange"], label="① 시장 전체 수준 (HAR)"), Patch(color=C["blue"], label="② × 종목 배수 (AI) = 최종 예측"),
                   Patch(color=C["gray"], label="실제 7월")], fontsize=8, loc="upper left")
ax.set_ylim(0, 150); ax.set_ylabel("7월 연 변동성 (%)")
ax.set_title("2026년 6월 말, 하이브리드가 7월을 예측한 과정")
ax.grid(axis="x", visible=False)
fig.savefig(f"{OUT}/s_hybrid_example.png"); plt.close(fig)

# 7) 쉬운 이름의 변수 중요도
PLAIN = {"l_rv_q": "지난 3달 변동성", "l_pk_m": "하루 최고-최저가 차이", "l_rv_y": "지난 1년 변동성", "ret_q": "최근 3개월 상승률",
         "turn_m": "거래 활발함 (회전율)", "kosdaq": "코스닥 여부", "l_rv_m": "지난달 변동성", "ret_m": "최근 1개월 상승률",
         "l_idio_q": "시장과 무관한 흔들림", "ret_y": "최근 1년 상승률", "l_rv_w": "지난주 변동성", "beta": "시장 따라 움직이는 정도",
         "log_mcap": "회사 크기", "turn_shock": "거래 급증", "max_m": "한 달 중 최대 상승일"}
bst = lgb.Booster(model_file="outputs/lgbm_relative.txt")
Xs = pd.read_parquet("outputs/shap_sample_rel.parquet")
S = pd.DataFrame(shap.TreeExplainer(bst).shap_values(Xs), columns=Xs.columns)
base = [c for c in Xs.columns if not c.endswith("_cs")]
imp = pd.Series({b: (S[b] + S.get(b + "_cs", 0)).abs().mean() for b in base}).sort_values(ascending=False).head(8)
grp = lambda k: "v" if k.startswith("l_") else ("t" if k in ("turn_m", "turn_shock", "log_amt_m", "illiq_m", "limit_q", "zero_vol_q") else "c")
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.barh([PLAIN.get(k, k) for k in imp.index][::-1], imp.values[::-1], color=[gc[grp(k)] for k in imp.index][::-1], height=0.62)
ax.legend(handles=[Patch(color=C["gray"], label="과거 변동성"), Patch(color=C["blue"], label="회사 특징"),
                   Patch(color=C["orange"], label="거래 특징")], fontsize=8, loc="lower right")
ax.set_xlabel("예측에 미친 영향 (평균 |SHAP|)"); ax.set_title("모델이 중요하게 본 정보 상위 8")
ax.grid(axis="y", visible=False)
fig.savefig(f"{OUT}/s_shap_plain.png"); plt.close(fig)
print(rows); print(imp.round(3))

# 8) 모델별 RMSE와 R² 나란히
reg = pd.read_csv("outputs/table_regression.csv", index_col=0)
names = {"Naive(과거 21일 RV)": "Naive", "HAR 회귀": "HAR", "선형회귀(전체 피처)": "선형회귀 (참고)",
         "Random Forest": "Random Forest (참고)", "LightGBM": "LightGBM", HYB: "하이브리드 (제안)"}
order = ["Naive(과거 21일 RV)", "선형회귀(전체 피처)", "Random Forest", "LightGBM", "HAR 회귀", HYB][::-1]
colr = {HYB: C["blue"], "HAR 회귀": C["orange"], "LightGBM": C["violet"]}
fig, axs = plt.subplots(1, 2, figsize=(8.4, 5.6), sharey=True)
for ax, met, lab, lim in [(axs[0], "RMSE", "RMSE (오차) · 짧을수록 정확", (0.36, 0.48)), (axs[1], "R2_OOS", "R² (설명력) · 길수록 좋음 (1이 만점)", (0, 0.55))]:
    vals = [reg.loc[k, met] for k in order]
    ax.barh([names[k] for k in order], vals, color=[colr.get(k, C["gray"]) for k in order], height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + (lim[1]-lim[0]) * 0.01, i, f"{round(v + 1e-9, 3):.3f}", va="center", fontsize=9, color=C["text"])
    ax.set_xlim(*lim); ax.set_title(lab, fontsize=11); ax.grid(axis="y", visible=False)
fig.suptitle("모델별 성능 (테스트 2024.01–2026.10)", fontsize=13, fontweight="bold", color=C["text"])
fig.tight_layout()
fig.savefig(f"{OUT}/s_results_rmse_r2.png"); plt.close(fig)
