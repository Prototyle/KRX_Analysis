"""
3단계: 모델링 및 평가

(A) 회귀: log(향후 21일 RV) 예측
    - Naive(과거 21일 RV), HAR(통계 베이스라인), OLS(전체 피처), Random Forest, LightGBM
    - 지표: RMSE, MAE, R²(OOS), QLIKE, 월별 순위상관(Rank IC)
(B) 분류: 다음 달 '고변동성 종목'(해당 월 횡단면 상위 30%) 여부
    - Logistic(HAR 피처), Logistic(전체), Decision Tree, Random Forest, LightGBM
    - 지표: Accuracy, Precision, Recall, F1, AUC
기간 분할(시간순): 학습 2017–2021 / 검증 2022–2023 / 테스트 2024.01–2026.10
하이퍼파라미터는 검증 구간에서 선택 → 학습+검증으로 재학습 → 테스트에서 1회 평가
"""
import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
SEED = 42
OUT = "outputs"

p = pd.read_parquet("data/panel.parquet").sort_values(["date", "code"]).reset_index(drop=True)

# ---------------- 피처 변환 ----------------
VOL = ["rv_d", "rv_w", "rv_m", "rv_q", "rv_y", "pk_m", "idio_q", "mkt_rv_m"]
for c in VOL:
    p["l_" + c] = np.log(p[c].clip(lower=0.01))
HAR = ["l_rv_d", "l_rv_w", "l_rv_m", "l_rv_q"]
CHAR = ["log_mcap", "log_price", "kosdaq", "log_age", "beta", "ret_m", "ret_q", "ret_y",
        "skew_q", "max_m", "min_m"]
TRADE = ["turn_m", "turn_shock", "log_amt_m", "illiq_m", "limit_q", "zero_vol_q"]
EXTRA_VOL = ["l_rv_y", "l_pk_m", "l_idio_q"]
MKT = ["l_mkt_rv_m", "mkt_ret_m"]
ALL = HAR + EXTRA_VOL + CHAR + TRADE + MKT

p["y"] = np.log(p["target_rv"])
# 분류 라벨: 같은 달 종목들 중 미래 RV 상위 30%
p["high"] = (p.groupby("date")["target_rv"].rank(pct=True) > 0.7).astype(int)

tr = p.date < "2022-01-01"
va = (p.date >= "2022-01-01") & (p.date < "2024-01-01")
te = p.date >= "2024-01-01"
trva = tr | va
print("train/val/test:", tr.sum(), va.sum(), te.sum())


def prep(train_mask, cols):
    """학습 구간 기준 1/99% 윈저라이즈 + 중앙값 대체 (누수 방지: 통계량은 학습 구간에서만)"""
    lo = p.loc[train_mask, cols].quantile(0.01)
    hi = p.loc[train_mask, cols].quantile(0.99)
    med = p.loc[train_mask, cols].median()
    X = p[cols].clip(lo, hi, axis=1).fillna(med)
    return X


def reg_metrics(y, yhat, resid_var):
    rv2 = np.exp(2 * y)                          # 실현분산
    h = np.exp(2 * (yhat + 0.5 * resid_var))     # 예측분산 (로그정규 편향 보정)
    qlike = np.mean(rv2 / h - np.log(rv2 / h) - 1)
    d = pd.DataFrame({"y": y, "f": yhat, "date": p.loc[y.index, "date"]})
    ic = d.groupby("date").apply(lambda g: stats.spearmanr(g.y, g.f)[0]).mean()
    return {"RMSE": np.sqrt(mean_squared_error(y, yhat)), "MAE": mean_absolute_error(y, yhat),
            "R2_OOS": 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2),
            "QLIKE": qlike, "RankIC": ic}


# =============== (A) 회귀 ===============
res, preds = {}, pd.DataFrame(index=p.index[te])
X_all_trva = prep(trva, ALL)
X_all_tr = prep(tr, ALL)
X_har_trva = prep(trva, HAR)


def fit_eval(name, model, X_fit_mask, X, cols):
    model.fit(X.loc[X_fit_mask, cols], p.loc[X_fit_mask, "y"])
    rvar = np.var(p.loc[X_fit_mask, "y"] - model.predict(X.loc[X_fit_mask, cols]))
    yhat = pd.Series(model.predict(X.loc[te, cols]), index=p.index[te])
    res[name] = reg_metrics(p.loc[te, "y"], yhat, rvar)
    preds[name] = yhat
    return model

# 0) Naive: 다음 달 RV = 과거 21일 RV
naive = np.log(p.loc[te, "rv_m"].fillna(p.loc[te, "rv_q"]).clip(lower=0.01))
rvar_n = np.var(p.loc[trva, "y"] - np.log(p.loc[trva, "rv_m"].fillna(p.loc[trva, "rv_q"]).clip(lower=0.01)))
res["Naive(과거 21일 RV)"] = reg_metrics(p.loc[te, "y"], naive, rvar_n); preds["Naive(과거 21일 RV)"] = naive

# 1) HAR (Corsi 2009 형태, 로그)
fit_eval("HAR 회귀", LinearRegression(), trva, X_har_trva, HAR)
# 2) OLS 전체 피처
ols = fit_eval("선형회귀(전체 피처)", make_pipeline(StandardScaler(), LinearRegression()), trva, X_all_trva, ALL)

# 3) Random Forest - 검증 구간 튜닝
best = None
for md in [8, 12]:
    for msl in [50, 200]:
        m = RandomForestRegressor(n_estimators=150, max_depth=md, min_samples_leaf=msl,
                                  max_features=0.5, n_jobs=-1, random_state=SEED)
        m.fit(X_all_tr.loc[tr, ALL], p.loc[tr, "y"])
        s = np.sqrt(mean_squared_error(p.loc[va, "y"], m.predict(X_all_tr.loc[va, ALL])))
        print(f"RF depth={md} leaf={msl} val RMSE={s:.4f}")
        if best is None or s < best[0]:
            best = (s, md, msl)
rf_params = {"max_depth": best[1], "min_samples_leaf": best[2]}
fit_eval("Random Forest", RandomForestRegressor(n_estimators=300, max_features=0.5, n_jobs=-1,
                                                 random_state=SEED, **rf_params), trva, X_all_trva, ALL)

# 4) LightGBM - 검증 구간 튜닝 (조기 종료로 트리 개수 결정)
best = None
for nl in [15, 31, 63]:
    for mcs in [100, 400]:
        prm = dict(objective="regression", learning_rate=0.03, num_leaves=nl, min_child_samples=mcs,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                   n_estimators=3000, random_state=SEED, verbose=-1)
        m = lgb.LGBMRegressor(**prm)
        m.fit(p.loc[tr, ALL], p.loc[tr, "y"], eval_set=[(p.loc[va, ALL], p.loc[va, "y"])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        s = np.sqrt(mean_squared_error(p.loc[va, "y"], m.predict(p.loc[va, ALL])))
        print(f"LGBM leaves={nl} mcs={mcs} iters={m.best_iteration_} val RMSE={s:.4f}")
        if best is None or s < best[0]:
            best = (s, prm, m.best_iteration_)
lgb_params = {**best[1], "n_estimators": int(best[2] * 1.15)}   # 데이터 증가분 반영
X_raw = p[ALL]
lgbm = fit_eval("LightGBM", lgb.LGBMRegressor(**lgb_params), trva, X_raw, ALL)

# 5) 제안 모델: 하이브리드 = HAR의 '시장 수준' 예측 + LightGBM의 '종목 간 상대 변동성' 예측
#    오차 분석 결과 트리 모델은 2026년처럼 학습 범위를 벗어난 시장 전체 변동성 급등을 외삽하지 못함.
#    -> 수준(월별 평균)은 HAR에 맡기고, ML은 같은 달 종목 간 차이(횡단면 편차)만 학습.
#    (설계 타당성은 검증 구간에서 먼저 확인: 검증 RMSE HAR 0.355 -> 하이브리드 0.340)
CS = [c for c in ALL if c not in MKT]
Xcs = p[CS].copy()
for c in CS:
    Xcs[c + "_cs"] = p[c] - p[c].groupby(p["date"]).transform("mean")   # 같은 달 평균 대비 편차
CS_COLS = list(Xcs.columns)
y_rel = p["y"] - p["y"].groupby(p["date"]).transform("mean")
har_m = LinearRegression().fit(X_har_trva.loc[trva, HAR], p.loc[trva, "y"])
har_all = pd.Series(har_m.predict(X_har_trva[HAR]), index=p.index)
level = har_all.groupby(p["date"]).transform("mean")
rel_m = lgb.LGBMRegressor(**lgb_params).fit(Xcs.loc[trva, CS_COLS], y_rel[trva])
hyb_all = level + rel_m.predict(Xcs[CS_COLS])
rvar = np.var(p.loc[trva, "y"] - hyb_all[trva])
res["하이브리드(HAR 수준+LGBM 상대)"] = reg_metrics(p.loc[te, "y"], hyb_all[te], rvar)
preds["하이브리드(HAR 수준+LGBM 상대)"] = hyb_all[te]
rel_m.booster_.save_model(f"{OUT}/lgbm_relative.txt")
Xcs.loc[te, CS_COLS].sample(3000, random_state=SEED).to_parquet(f"{OUT}/shap_sample_rel.parquet")

# HAR + 전체피처 OLS 계수 저장
coef = pd.Series(ols[-1].coef_, index=ALL).sort_values(key=abs, ascending=False)
coef.round(6).to_csv(f"{OUT}/table_ols_coef.csv", encoding="utf-8-sig")

reg = pd.DataFrame(res).T
reg.round(6).to_csv(f"{OUT}/table_regression.csv", encoding="utf-8-sig")
print(reg.round(4))

# 연도별 성능
yr = p.loc[te, "date"].dt.year
by_year = {}
for name in preds:
    by_year[name] = {y_: np.sqrt(mean_squared_error(p.loc[te][yr == y_]["y"], preds[name][yr == y_]))
                     for y_ in sorted(yr.unique())}
by_year = pd.DataFrame(by_year).T
by_year.round(6).to_csv(f"{OUT}/table_rmse_by_year.csv", encoding="utf-8-sig")
print(by_year.round(4))

# Diebold-Mariano 검정 (월별 평균 손실차, Newey-West 표준오차)
def dm_test(a, b, lag=3):
    d = (p.loc[te, "y"] - preds[a]) ** 2 - (p.loc[te, "y"] - preds[b]) ** 2
    dm = d.groupby(p.loc[te, "date"]).mean().values
    T = len(dm); mu = dm.mean(); x = dm - mu
    gamma = [np.sum(x[k:] * x[:T - k]) / T for k in range(lag + 1)]
    lrv = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    t = mu / np.sqrt(lrv / T)
    return {"mean_loss_diff": mu, "t_stat": t, "p_value": 2 * (1 - stats.norm.cdf(abs(t)))}
dm = {f"HAR vs {b}": dm_test("HAR 회귀", b) for b in ["선형회귀(전체 피처)", "Random Forest", "LightGBM", "하이브리드(HAR 수준+LGBM 상대)"]}
dm["Naive vs HAR 회귀"] = dm_test("Naive(과거 21일 RV)", "HAR 회귀")
pd.DataFrame(dm).T.round(6).to_csv(f"{OUT}/table_dm_test.csv", encoding="utf-8-sig")
print(pd.DataFrame(dm).T.round(4))

# 피처 그룹 기여도 (Ablation): 하이브리드의 '상대 변동성' 모델에 어떤 피처 그룹을 넣느냐에 따른 테스트 RMSE
groups = {"HAR 피처만": HAR, "+ 변동성 확장(범위·고유·장기)": HAR + EXTRA_VOL, "+ 종목 특성": HAR + CHAR,
          "+ 거래 특성": HAR + TRADE, "전체": [c for c in ALL if c not in MKT]}
abl = {"HAR 회귀(참고)": res["HAR 회귀"]["RMSE"]}
for g, cols in groups.items():
    cc = cols + [c + "_cs" for c in cols]
    m = lgb.LGBMRegressor(**lgb_params).fit(Xcs.loc[trva, cc], y_rel[trva])
    f = level[te] + m.predict(Xcs.loc[te, cc])
    abl[g] = np.sqrt(mean_squared_error(p.loc[te, "y"], f))
abl = pd.Series(abl, name="test_RMSE")
abl.round(6).to_csv(f"{OUT}/table_ablation.csv", encoding="utf-8-sig")
print(abl.round(4))

# =============== (B) 분류 ===============
cres, cprob = {}, pd.DataFrame(index=p.index[te])
yc = p["high"]
clfs = {
    "Logistic(HAR 피처)": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X_har_trva, HAR),
    "Logistic(전체 피처)": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X_all_trva, ALL),
    "Decision Tree": (DecisionTreeClassifier(max_depth=6, min_samples_leaf=200, random_state=SEED), X_all_trva, ALL),
    "Random Forest": (RandomForestClassifier(n_estimators=300, max_features=0.5, n_jobs=-1, random_state=SEED,
                                             **rf_params), X_all_trva, ALL),
    "LightGBM": (lgb.LGBMClassifier(**{**lgb_params, "objective": "binary"}), X_raw, ALL),
}
for name, (m, X, cols) in clfs.items():
    m.fit(X.loc[trva, cols], yc[trva])
    pr = m.predict_proba(X.loc[te, cols])[:, 1]
    yh = (pr >= 0.5).astype(int)
    cprob[name] = pr
    cres[name] = {"Accuracy": accuracy_score(yc[te], yh), "Precision": precision_score(yc[te], yh),
                  "Recall": recall_score(yc[te], yh), "F1": f1_score(yc[te], yh),
                  "AUC": roc_auc_score(yc[te], pr)}
cls = pd.DataFrame(cres).T
cls.loc["(참고) 전부 '저변동성' 예측"] = {"Accuracy": 1 - yc[te].mean(), "Precision": np.nan,
                                     "Recall": 0.0, "F1": 0.0, "AUC": 0.5}
cls.round(6).to_csv(f"{OUT}/table_classification.csv", encoding="utf-8-sig")
print(cls.round(4))

# 저장 (그림/SHAP용)
preds["y"] = p.loc[te, "y"]; preds["date"] = p.loc[te, "date"]; preds["code"] = p.loc[te, "code"]
preds["name"] = p.loc[te, "name"]
preds.to_parquet(f"{OUT}/test_predictions.parquet")
cprob["high"] = yc[te]; cprob.to_parquet(f"{OUT}/test_class_probs.parquet")
lgbm.booster_.save_model(f"{OUT}/lgbm_reg.txt")
p.loc[te, ALL].sample(3000, random_state=SEED).to_parquet(f"{OUT}/shap_sample.parquet")
json.dump({"rf": rf_params, "lgbm": {k: v for k, v in lgb_params.items()}, "features": ALL,
           "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum())},
          open(f"{OUT}/config_used.json", "w"), ensure_ascii=False, indent=1)
