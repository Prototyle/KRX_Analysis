"""
1단계: 원천 데이터 -> 종목×월 패널 데이터셋 생성

원천: FinanceData/marcap (KRX 정보데이터시스템 일별 전종목 시세·시가총액, 상장폐지 종목 포함)
      https://github.com/FinanceData/marcap

예측 시점 t = 매월 마지막 거래일
타깃      = t+1 ~ t+21 거래일 일별 로그수익률의 연율화 표준편차 (실현변동성, RV)
피처      = t 시점까지의 정보만 사용 (미래 정보 누수 방지)

사용법: python src/build_dataset.py --marcap_dir ../marcap/data --start 2016 --end 2026
"""
import argparse
import os

import numpy as np
import pandas as pd

H = 21          # 예측 구간(거래일)
ANN = np.sqrt(252)
TOP_N = 500     # 매 시점 시가총액 상위 N개 종목
MIN_PRICE = 1000


def load_raw(marcap_dir, start, end):
    cols = ["Date", "Code", "Name", "Market", "Close", "ChangesRatio", "Volume",
            "Amount", "Open", "High", "Low", "Marcap"]
    frames = []
    for y in range(start, end + 1):
        f = os.path.join(marcap_dir, f"marcap-{y}.parquet")
        d = pd.read_parquet(f, columns=cols)
        d = d[d["Market"].isin(["KOSPI", "KOSDAQ", "KOSDAQ GLOBAL"])]
        d = d[d["Code"].str.endswith("0")]                       # 보통주만 (우선주 제외)
        d = d[~d["Name"].str.contains("스팩|리츠|REIT", regex=True)]  # SPAC·리츠 제외
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["Market"] = df["Market"].replace({"KOSDAQ GLOBAL": "KOSDAQ"})
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.drop_duplicates(["Date", "Code"])
    return df


def wide(df, col):
    return df.pivot(index="Date", columns="Code", values=col).astype("float64")


def main(a):
    df = load_raw(a.marcap_dir, a.start, a.end)
    print("raw rows:", len(df), "codes:", df.Code.nunique())

    vol = wide(df, "Volume")
    traded = vol > 0
    # KRX 등락률(ChangesRatio)은 기준가 조정(액면분할·증자 등)이 반영된 수익률
    r = np.log1p(wide(df, "ChangesRatio") / 100.0).where(traded)
    amt = wide(df, "Amount").where(traded)
    mcap = wide(df, "Marcap")
    close = wide(df, "Close")
    hi, lo = wide(df, "High").where(traded), wide(df, "Low").where(traded)
    kosdaq = (df.pivot(index="Date", columns="Code", values="Market") == "KOSDAQ")
    listed = mcap.notna()
    names = df.drop_duplicates("Code", keep="last").set_index("Code")["Name"]
    del df

    # 상장 경과 거래일 수 (데이터 시작 이전 상장 종목은 하한값)
    age = listed.cumsum()

    # ---------- 일별 지표 ----------
    turn = amt / mcap                                   # 회전율 (거래대금/시총)
    pk = (np.log(hi / lo) ** 2) / (4 * np.log(2))       # Parkinson 일중 분산
    illiq = r.abs() / (amt / 1e8)                       # Amihud 비유동성 (|r| / 거래대금(억원))
    limit = (r.abs() >= np.log(1.29)).astype(float).where(traded)  # 상·하한가 근접

    # 시장 수익률: 시가총액 가중 (전일 시총 가중)
    w = mcap.shift(1)
    mkt = (r.fillna(0) * w).sum(axis=1) / w.where(r.notna()).sum(axis=1)

    def rstd(x, n, mp):
        return x.rolling(n, min_periods=mp).std()

    # 메모리 절약: 각 피처를 계산하자마자 월말 시점 행만 남김
    dates = r.index.to_series()
    month_ends = dates.groupby([dates.dt.year, dates.dt.month]).max().values
    pos = {d: i for i, d in enumerate(r.index)}
    month_ends = [d for d in month_ends if pos[d] + H < len(r.index) and pos[d] >= 252]

    F = {
        "rv_d": lambda: r.abs() * ANN,
        "rv_w": lambda: rstd(r, 5, 4) * ANN,
        "rv_m": lambda: rstd(r, 21, 15) * ANN,
        "rv_q": lambda: rstd(r, 63, 45) * ANN,
        "rv_y": lambda: rstd(r, 252, 180) * ANN,
        "pk_m": lambda: np.sqrt(pk.rolling(21, min_periods=15).mean()) * ANN,
        "ret_m": lambda: r.rolling(21, min_periods=15).sum(),
        "ret_q": lambda: r.rolling(63, min_periods=45).sum(),
        "ret_y": lambda: r.rolling(252, min_periods=180).sum(),
        "max_m": lambda: r.rolling(21, min_periods=15).max(),
        "min_m": lambda: r.rolling(21, min_periods=15).min(),
        "skew_q": lambda: r.rolling(63, min_periods=45).skew(),
        "log_mcap": lambda: np.log(mcap),
        "log_price": lambda: np.log(close),
        "turn_m": lambda: np.log(turn.rolling(21, min_periods=15).mean() + 1e-6),
        "turn_shock": lambda: np.log((turn.rolling(5, min_periods=3).mean() + 1e-6) /
                             (turn.rolling(63, min_periods=45).mean() + 1e-6)),
        "log_amt_m": lambda: np.log(amt.rolling(21, min_periods=15).mean() + 1),
        "illiq_m": lambda: np.log(illiq.rolling(21, min_periods=15).mean() + 1e-6),
        "limit_q": lambda: limit.rolling(63, min_periods=45).sum(),
        "zero_vol_q": lambda: (~traded & listed).astype(float).rolling(63, min_periods=1).sum(),
        "kosdaq": lambda: kosdaq.astype(float),
        "log_age": lambda: np.log(age),
    }
    feats = {}
    for k, fn in F.items():
        feats[k] = fn().loc[month_ends].astype("float32")
    del F, turn, pk, illiq, limit, hi, lo, amt, kosdaq, age
    # 베타 / 고유변동성 (126일)
    m = pd.DataFrame(np.repeat(mkt.values[:, None], r.shape[1], 1), index=r.index, columns=r.columns).where(r.notna())
    cov = (r * m).rolling(126, min_periods=90).mean() - r.rolling(126, min_periods=90).mean() * m.rolling(126, min_periods=90).mean()
    var_m = m.rolling(126, min_periods=90).var(ddof=0)
    beta = cov / var_m
    feats["beta"] = beta.loc[month_ends]
    resid = r - beta * m
    feats["idio_q"] = (rstd(resid, 63, 45) * ANN).loc[month_ends]
    del m, cov, var_m, beta, resid

    # 시장 환경 피처 (모든 종목 공통)
    mkt_rv_m = mkt.rolling(21).std() * ANN
    mkt_ret_m = mkt.rolling(21).sum()

    # ---------- 타깃: 미래 21거래일 실현변동성 ----------
    fut_std = (r[::-1].rolling(H, min_periods=10).std()[::-1].shift(-1) * ANN).loc[month_ends]
    fut_n = r.notna()[::-1].rolling(H, min_periods=1).sum()[::-1].shift(-1).loc[month_ends]
    mcap_me, traded_me, close_me = mcap.loc[month_ends], traded.loc[month_ends], close.loc[month_ends]

    # ---------- 월말 예측 시점별 유니버스 ----------

    rows = []
    for d in month_ends:
        mc = mcap_me.loc[d]
        ok = mc.notna() & traded_me.loc[d] & (close_me.loc[d] >= MIN_PRICE)
        ok &= feats["rv_q"].loc[d].notna()
        uni = mc[ok].sort_values(ascending=False).index[:TOP_N]
        rec = pd.DataFrame({k: v.loc[d, uni] for k, v in feats.items()})
        rec["mkt_rv_m"] = mkt_rv_m.loc[d]
        rec["mkt_ret_m"] = mkt_ret_m.loc[d]
        rec["target_rv"] = fut_std.loc[d, uni]
        rec["target_n"] = fut_n.loc[d, uni]
        rec["date"] = d
        rec["code"] = uni
        rows.append(rec.reset_index(drop=True))
    panel = pd.concat(rows, ignore_index=True)
    panel["name"] = panel["code"].map(names)

    # 이후 상장폐지 등으로 미래 관측이 10일 미만이면 타깃 결측 -> 제외(건수 기록)
    n0 = len(panel)
    panel = panel[panel["target_rv"].notna() & (panel["target_rv"] > 0)]
    print(f"panel rows: {len(panel)} (dropped {n0-len(panel)} without future data)")
    panel.to_parquet(a.out, index=False)
    mkt.rename("mkt_ret").to_frame().to_parquet(a.out.replace(".parquet", "_market.parquet"))
    print("saved", a.out, panel["date"].min().date(), "~", panel["date"].max().date())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--marcap_dir", default="../marcap/data")
    p.add_argument("--start", type=int, default=2016)
    p.add_argument("--end", type=int, default=2026)
    p.add_argument("--out", default="data/panel.parquet")
    main(p.parse_args())
