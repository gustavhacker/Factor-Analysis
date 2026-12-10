"""Phase 5: ML on the KPIs, walk-forward, with SHAP interpretation.

Setup
  - Features: the analysed KPIs as percentile ranks within each date
    (centred: 0 = median company). Missing stays missing for LightGBM;
    Ridge gets 0 (= median).
  - Target: rank of the 1-year forward return within each date (centred).
  - Walk-forward, expanding window: to predict date t, train only on dates
    d with d + 4 quarters <= t, i.e. whose 1-year outcome was fully known
    at t. Needs MIN_TRAIN_DATES dates before the first test.

Models compared out of sample
  - size_only     market cap rank (the strongest single KPI in Phase 4)
  - ic_weighted   KPI ranks weighted by their mean IC in the training data
  - ridge         linear regression with L2 penalty
  - lightgbm      small, regularized gradient-boosted trees

Interpretation (LightGBM fit on all dates)
  - SHAP importance: mean |SHAP| per KPI
  - SHAP shapes: average SHAP per KPI decile, with the KPI's real value
    range in that decile (to read thresholds like "EV/EBIT below 12")

Run from the project root:
    python -m src.models
Output: results/ml/*.csv
"""
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.analysis import newey_west_t
from src.config import ROOT
from src.factors import analysed_kpis, kpi_table, load_factors

TARGET = "ret_fwd_4q"
HORIZON_Q = 4
MIN_TRAIN_DATES = 6
MIN_OBS_PER_DATE = 50
OUT_DIR = ROOT / "results" / "ml"

LGB_PARAMS = dict(n_estimators=300, learning_rate=0.02, num_leaves=8,
                  min_child_samples=100, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, random_state=0)
RIDGE_ALPHA = 10.0


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def prepare() -> tuple[pd.DataFrame, list[str]]:
    feats = analysed_kpis()
    f = load_factors()
    f = f[f.in_universe & f[TARGET].notna()].copy()
    f = f[f.groupby("date").ticker.transform("size") >= MIN_OBS_PER_DATE]
    ranks = f.groupby("date")[feats].rank(pct=True) - 0.5
    f[[c + "_r" for c in feats]] = ranks.values
    f["y"] = f.groupby("date")[TARGET].rank(pct=True) - 0.5
    return f.reset_index(drop=True), feats


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def fit_predict(train: pd.DataFrame, test: pd.DataFrame, feats: list[str]) -> dict:
    """Return {model_name: predictions for test} and the fitted LightGBM."""
    Xr = [c + "_r" for c in feats]
    preds = {"size_only": test["log_market_cap_r"].fillna(0).to_numpy()}

    # IC-weighted composite: weights = mean training IC of each KPI
    ics = train.groupby("date").apply(
        lambda g: g[Xr].corrwith(g.y), include_groups=False).mean()
    preds["ic_weighted"] = (test[Xr].fillna(0) * ics.fillna(0).values).sum(axis=1).to_numpy()

    ridge = Ridge(alpha=RIDGE_ALPHA).fit(train[Xr].fillna(0), train.y)
    preds["ridge"] = ridge.predict(test[Xr].fillna(0))

    gbm = lgb.LGBMRegressor(**LGB_PARAMS).fit(train[Xr], train.y)
    preds["lightgbm"] = gbm.predict(test[Xr])
    return preds, gbm


def walk_forward(f: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = sorted(f.date.unique())
    rows, importances = [], []
    for t in dates:
        known = [d for d in dates if d + pd.offsets.QuarterEnd(HORIZON_Q) <= t]
        if len(known) < MIN_TRAIN_DATES:
            continue
        train, test = f[f.date.isin(known)], f[f.date == t]
        preds, gbm = fit_predict(train, test, feats)
        out = test[["date", "ticker", "y", TARGET]].copy()
        for name, p in preds.items():
            out[name] = p
        rows.append(out)
        shap = gbm.booster_.predict(test[[c + "_r" for c in feats]], pred_contrib=True)[:, :-1]
        importances.append(pd.Series(np.abs(shap).mean(axis=0), index=feats, name=t))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(importances)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
MODELS = ["size_only", "ic_weighted", "ridge", "lightgbm"]


def evaluate(oos: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ic = oos.groupby("date").apply(
        lambda g: g[MODELS].rank().corrwith(g.y.rank()), include_groups=False)
    rows = []
    for m in MODELS:
        g = oos[["date", m, TARGET]].copy()
        g["q"] = g.groupby("date")[m].transform(
            lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
        med = g.groupby(["date", "q"])[TARGET].median().unstack()
        med = med.sub(g.groupby("date")[TARGET].median(), axis=0).mean()
        rows.append({"model": m, "oos_mean_ic": ic[m].mean(),
                     "t_stat_nw": newey_west_t(ic[m], HORIZON_Q - 1),
                     "hit_rate": (ic[m] > 0).mean(),
                     "Q1_median_excess": med[1], "Q5_median_excess": med[5],
                     "Q5_minus_Q1": med[5] - med[1]})
    return pd.DataFrame(rows).set_index("model"), ic


# --------------------------------------------------------------------------
# Interpretation
# --------------------------------------------------------------------------
def interpret(f: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    Xr = [c + "_r" for c in feats]
    gbm = lgb.LGBMRegressor(**LGB_PARAMS).fit(f[Xr], f.y)
    shap = pd.DataFrame(gbm.booster_.predict(f[Xr], pred_contrib=True)[:, :-1],
                        columns=feats, index=f.index)
    labels = kpi_table().set_index("name")["label"]
    imp = (shap.abs().mean().rename("mean_abs_shap").to_frame()
           .join(labels).sort_values("mean_abs_shap", ascending=False))
    imp["share"] = imp.mean_abs_shap / imp.mean_abs_shap.sum()

    # Shape: average SHAP per decile of the KPI (and for 'missing')
    shapes = []
    for k in feats:
        dec = pd.qcut(f[k + "_r"], 10, labels=False, duplicates="drop") + 1
        dec = dec.astype("Int64").astype(str).replace("<NA>", "missing")
        g = pd.DataFrame({"decile": dec, "shap": shap[k], "value": f[k]})
        s = g.groupby("decile").agg(avg_shap=("shap", "mean"), n=("shap", "size"),
                                    kpi_min=("value", "min"), kpi_median=("value", "median"),
                                    kpi_max=("value", "max")).reset_index()
        s.insert(0, "kpi", k)
        shapes.append(s)
    shapes = pd.concat(shapes, ignore_index=True)

    ridge = Ridge(alpha=RIDGE_ALPHA).fit(f[Xr].fillna(0), f.y)
    coefs = pd.Series(ridge.coef_, index=feats, name="ridge_coef").sort_values()
    return imp, shapes, coefs


def run():
    f, feats = prepare()
    oos, imp_by_date = walk_forward(f, feats)
    metrics, ic = evaluate(oos)
    imp, shapes, coefs = interpret(f, feats)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    oos.to_parquet(OUT_DIR / "oos_predictions.parquet", index=False)  # used by the backtest
    metrics.to_csv(OUT_DIR / "oos_metrics.csv")
    ic.to_csv(OUT_DIR / "oos_ic_by_date.csv")
    imp_by_date.to_csv(OUT_DIR / "shap_importance_by_date.csv")
    imp.to_csv(OUT_DIR / "shap_importance.csv")
    shapes.to_csv(OUT_DIR / "shap_shapes.csv", index=False)
    coefs.to_csv(OUT_DIR / "ridge_coefs.csv")
    return f, oos, metrics, ic, imp, shapes, coefs, imp_by_date


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 250)
    f, oos, metrics, ic, imp, shapes, coefs, imp_by_date = run()
    print(f"rows {len(f):,}, dates {f.date.nunique()}, test dates {oos.date.nunique()} "
          f"({oos.date.min():%Y-%m} -> {oos.date.max():%Y-%m})\n")
    print("Out-of-sample:")
    print(metrics.round(3).to_string())
    print("\nOOS IC by date:")
    print(ic.round(3).to_string())
    print("\nSHAP importance (LightGBM, all data):")
    print(imp.round(4).to_string())
    print("\nRidge coefficients (all data):")
    print(coefs.round(3).to_string())
