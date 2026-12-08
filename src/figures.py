"""4단계: 결과 시각화 및 해석 (모델 비교, 연도별 성능, 5분위 검증, SHAP, ROC)"""
import os, sys; sys.path.insert(0, os.path.dirname(__file__))
import lightgbm as lgb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import roc_curve
from style import C

OUT = "outputs"
F = f"{OUT}/figures"
HYB = "하이브리드(HAR 수준+LGBM 상대)"
SHORT = {"Naive(과거 21일 RV)": "Naive", "HAR 회귀": "HAR", "선형회귀(전체 피처)": "선형회귀",
         "Random Forest": "Random Forest", "LightGBM": "LightGBM", HYB: "하이브리드(제안)"}

reg = pd.read_csv(f"{OUT}/table_regression.csv", index_col=0)
yr = pd.read_csv(f"{OUT}/table_rmse_by_year.csv", index_col=0)
pr = pd.read_parquet(f"{OUT}/test_predictions.parquet")

# 1) 모델별 테스트 RMSE
fig, ax = plt.subplots(figsize=(7, 3.4))
order = reg["RMSE"].sort_values(ascending=False)
cols = [C["blue"] if k == HYB else (C["orange"] if k == "HAR 회귀" else C["gray"]) for k in order.index]
ax.barh([SHORT[k] for k in order.index], order.values, color=cols, height=0.6)
for i, v in enumerate(order.values):
    ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9, color=C["text"])
ax.set_xlim(0.35, 0.475); ax.set_xlabel("테스트 RMSE (log RV, 낮을수록 좋음)")
ax.set_title("모델별 예측 오차 (테스트: 2024.01~2026.10)"); ax.grid(axis="y", visible=False)
fig.savefig(f"{F}/fig_model_rmse.png"); plt.close(fig)

# 2) 연도별 RMSE: 기존 5개 모델(_base) / 하이브리드 포함 6개 모델
MODELS = ["Naive(과거 21일 RV)", "HAR 회귀", "선형회귀(전체 피처)", "Random Forest", "LightGBM", HYB]
MCOL = {"Naive(과거 21일 RV)": C["gray"], "HAR 회귀": C["orange"], "선형회귀(전체 피처)": C["yellow"],
        "Random Forest": C["aqua"], "LightGBM": C["violet"], HYB: C["blue"]}
for models, fname, title in [
        (MODELS[:-1], "fig_rmse_by_year_base.png", "연도별 테스트 RMSE (기존 모델): 2026년 급변 국면에서 단독 모델은 HAR보다 나빠짐"),
        (MODELS, "fig_rmse_by_year.png", "연도별 테스트 RMSE: 하이브리드를 더하면 2026년에도 가장 낮음")]:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(yr.columns)); n = len(models); w = 0.81 / n
    for i, k in enumerate(models):
        xs = x + (i - (n - 1) / 2) * w
        ax.bar(xs, yr.loc[k].values, w * 0.9, color=MCOL[k], label=SHORT[k])
        for xi, v in zip(xs, yr.loc[k].values):
            ax.text(xi, v + 0.003, f"{v + 1e-9:.3f}", ha="center", va="bottom", fontsize=6.3, rotation=90, color=C["text"])
    ax.set_xticks(x, [f"{c}년" for c in yr.columns]); ax.set_ylim(0.3, 0.56)
    ax.set_ylabel("RMSE (낮을수록 좋음)"); ax.legend(ncol=n, fontsize=7.5, loc="upper left")
    ax.set_title(title); ax.title.set_fontsize(10.5); ax.grid(axis="x", visible=False)
    fig.savefig(f"{F}/{fname}"); plt.close(fig)

# 3) 예측 5분위별 실제 변동성 (월별로 예측값 기준 5분위 정렬)
pr["q"] = pr.groupby("date")[HYB].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
pr["rv"] = np.exp(pr["y"])
qq = pr.groupby("q")["rv"].mean()
qh = pr.assign(qh=pr.groupby("date")["HAR 회귀"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)).groupby("qh")["rv"].mean()
fig, ax = plt.subplots(figsize=(5.6, 3.5))
xx = np.arange(1, 6)
ax.bar(xx - 0.18, qh.values, 0.34, color=C["orange"], label="HAR")
ax.bar(xx + 0.18, qq.values, 0.34, color=C["blue"], label="하이브리드(제안)")
for i, v in enumerate(qq.values):
    ax.text(xx[i] + 0.18, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(xx, ["Q1\n(낮음)", "Q2", "Q3", "Q4", "Q5\n(높음)"])
ax.set_ylabel("실제 향후 21일 RV (평균)"); ax.legend(fontsize=8)
ax.set_title("예측 변동성 5분위별 실제 변동성"); ax.grid(axis="x", visible=False)
fig.savefig(f"{F}/fig_quintile.png"); plt.close(fig)
pd.DataFrame({"HAR": qh.values, "하이브리드": qq.values}, index=[f"Q{i}" for i in xx]).round(4) \
    .to_csv(f"{OUT}/table_quintile.csv", encoding="utf-8-sig")

# 4) SHAP - 하이브리드의 상대 변동성 모델
LABEL = {"l_rv_d": "1일 변동성", "l_rv_w": "5일 RV", "l_rv_m": "21일 RV", "l_rv_q": "63일 RV",
         "l_rv_y": "252일 RV", "l_pk_m": "Parkinson 범위변동성", "l_idio_q": "고유변동성", "beta": "시장 베타",
         "ret_m": "1개월 수익률", "ret_q": "3개월 수익률", "ret_y": "12개월 수익률", "max_m": "월중 최대 일수익률",
         "min_m": "월중 최소 일수익률", "skew_q": "수익률 왜도", "log_mcap": "시가총액(log)", "log_price": "주가(log)",
         "turn_m": "회전율(log)", "turn_shock": "거래량 급증도", "log_amt_m": "거래대금(log)",
         "illiq_m": "Amihud 비유동성", "limit_q": "상·하한가 횟수", "zero_vol_q": "거래정지일수",
         "kosdaq": "코스닥 여부", "log_age": "상장경과일(log)"}
bst = lgb.Booster(model_file=f"{OUT}/lgbm_relative.txt")
Xs = pd.read_parquet(f"{OUT}/shap_sample_rel.parquet")
sv = shap.TreeExplainer(bst).shap_values(Xs)
# 원변수와 그 횡단면 편차(_cs) 기여를 합산해 변수 단위 중요도로 정리
base = [c for c in Xs.columns if not c.endswith("_cs")]
S = pd.DataFrame(sv, columns=Xs.columns)
Sv = pd.DataFrame({b: S[b] + S.get(b + "_cs", 0) for b in base})
Xv = Xs[[b + "_cs" for b in base]].copy(); Xv.columns = base   # 색상: 같은 달 평균 대비 값
imp = Sv.abs().mean().sort_values(ascending=False)
imp.rename(index=LABEL).round(4).to_csv(f"{OUT}/table_shap_importance.csv", encoding="utf-8-sig")

top = imp.index[:12][::-1]
grp = {"l_rv_d": "v", "l_rv_w": "v", "l_rv_m": "v", "l_rv_q": "v", "l_rv_y": "v", "l_pk_m": "v", "l_idio_q": "v",
       "turn_m": "t", "turn_shock": "t", "log_amt_m": "t", "illiq_m": "t", "limit_q": "t", "zero_vol_q": "t"}
gc = {"v": C["gray"], "t": C["orange"], "c": C["blue"]}
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.barh([LABEL[t] for t in top], imp[top].values, color=[gc[grp.get(t, "c")] for t in top], height=0.62)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C["gray"], label="과거 변동성"), Patch(color=C["blue"], label="종목 특성"),
                   Patch(color=C["orange"], label="거래 특성")], fontsize=8, loc="lower right")
ax.set_xlabel("평균 |SHAP| (log RV 기여)"); ax.set_title("변수 중요도 상위 12 (하이브리드 상대변동성 모델)")
ax.grid(axis="y", visible=False)
fig.savefig(f"{F}/fig_shap_importance.png"); plt.close(fig)

plt.figure()
shap.summary_plot(Sv[imp.index[:12]].values, Xv[imp.index[:12]].rename(columns=LABEL), show=False,
                  plot_size=(7, 4.8), max_display=12)
plt.title("SHAP 요약: 변수 값(같은 달 평균 대비)과 예측 기여 방향", fontsize=11)
plt.savefig(f"{F}/fig_shap_beeswarm.png", bbox_inches="tight", dpi=200); plt.close()

# 5) 분류 ROC
cp = pd.read_parquet(f"{OUT}/test_class_probs.parquet")
from sklearn.metrics import roc_auc_score
fig, ax = plt.subplots(figsize=(4.6, 4.2))
cc = {"Logistic(HAR 피처)": C["orange"], "Logistic(전체 피처)": C["aqua"], "Random Forest": C["violet"],
      "LightGBM": C["blue"]}
for k, c in cc.items():
    fpr, tpr, _ = roc_curve(cp["high"], cp[k])
    ax.plot(fpr, tpr, color=c, lw=1.8, label=f"{k} (AUC {roc_auc_score(cp['high'], cp[k]):.3f})")
ax.plot([0, 1], [0, 1], color="#bbb", lw=1, ls="--")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("고변동성 종목 분류 ROC (테스트)"); ax.legend(fontsize=7, loc="lower right")
fig.savefig(f"{F}/fig_roc.png"); plt.close(fig)

print(imp.rename(index=LABEL).round(4).head(12))
print(pd.DataFrame({"HAR": qh, "HYB": qq}).round(3))
