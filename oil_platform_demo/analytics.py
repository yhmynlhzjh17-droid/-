# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parent / "data"
MERGED_PATH = DATA_DIR / "merged_monthly_data.csv"
PRED_PATH = DATA_DIR / "predictions.csv"

FEATURE_NAME_MAP = {
    "y_lag1": "油价滞后项",
    "dollar_index": "美元指数",
    "NonCommercial_Net": "非商业净持仓",
    "Commercial_Net": "商业净持仓",
    "Concentration_Index": "持仓集中度",
    "ovx": "原油波动率指数 OVX",
    "treasury10y": "美国10年期国债收益率",
    "fed_funds": "联邦基金利率",
    "energy_hy": "能源高收益债收益率",
    "non_usd_share": "非美元结算占比",
    "africa_coop": "非洲能源合作指标",
    "clean_energy_idx": "清洁能源创新指数",
    "demand_cpi": "需求侧 CPI",
    "supply_gpr": "地缘政治风险指数",
    "energy_spread": "能源债利差",
}

RISK_LABELS = ["低风险", "中风险", "高风险"]


def _pretty_feature(name: str) -> str:
    return FEATURE_NAME_MAP.get(name, name)


def load_merged() -> pd.DataFrame:
    df = pd.read_csv(MERGED_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    return df


def load_predictions() -> pd.DataFrame:
    df = pd.read_csv(PRED_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date")


def prepare_xy(df: pd.DataFrame, target_col: str = "y", max_missing_ratio: float = 0.5) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    work = df.copy()
    work = work.dropna(subset=[target_col])
    y = work[target_col].copy()
    feature_cols = [c for c in work.columns if c != target_col and pd.api.types.is_numeric_dtype(work[c])]
    keep = [c for c in feature_cols if work[c].notna().mean() >= (1 - max_missing_ratio)]
    if not keep:
        keep = feature_cols
    X = work[keep].ffill().bfill()
    if X.isna().any().any():
        X = X.fillna(X.median())
    return X, y, keep


def train_models(df: pd.DataFrame, target_col: str = "y", test_ratio: float = 0.2) -> Dict[str, dict]:
    X, y, feature_cols = prepare_xy(df, target_col=target_col)
    n = len(X)
    cut = int(n * (1 - test_ratio))
    X_train, X_test = X.iloc[:cut], X.iloc[cut:]
    y_train, y_test = y.iloc[:cut], y.iloc[cut:]

    scaler = StandardScaler()
    Xtr_sc = scaler.fit_transform(X_train)
    Xte_sc = scaler.transform(X_test)

    lin = LinearRegression().fit(Xtr_sc, y_train)
    ridge = Ridge(alpha=1.0, random_state=42).fit(Xtr_sc, y_train)
    rf = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42).fit(X_train, y_train)

    lin_pred = lin.predict(Xte_sc)
    ridge_pred = ridge.predict(Xte_sc)
    rf_pred = rf.predict(X_test)

    def metrics(y_true, y_pred):
        return {
            "r2": float(r2_score(y_true, y_pred)),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mape": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
        }

    return {
        "feature_cols": feature_cols,
        "test_index": y_test.index,
        "y_test": y_test,
        "linear": {**metrics(y_test, lin_pred), "pred": lin_pred, "coef": pd.Series(lin.coef_, index=feature_cols).sort_values(key=lambda s: s.abs(), ascending=False), "scaler": scaler, "model": lin},
        "ridge": {**metrics(y_test, ridge_pred), "pred": ridge_pred, "coef": pd.Series(ridge.coef_, index=feature_cols).sort_values(key=lambda s: s.abs(), ascending=False), "model": ridge},
        "rf": {**metrics(y_test, rf_pred), "pred": rf_pred, "feature_importance": pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False), "model": rf},
        "X_train": X_train,
        "X_test": X_test,
    }


def time_series_cv(df: pd.DataFrame, target_col: str = "y", n_splits: int = 5) -> pd.DataFrame:
    X, y, feature_cols = prepare_xy(df, target_col=target_col)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        scaler = StandardScaler()
        Xtr_sc = scaler.fit_transform(X_train)
        Xte_sc = scaler.transform(X_test)
        lin = LinearRegression().fit(Xtr_sc, y_train)
        ridge = Ridge(alpha=1.0, random_state=42).fit(Xtr_sc, y_train)
        rf = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42).fit(X_train, y_train)
        preds = {
            "linear": lin.predict(Xte_sc),
            "ridge": ridge.predict(Xte_sc),
            "rf": rf.predict(X_test),
        }
        for model_name, pred in preds.items():
            rows.append({
                "fold": fold,
                "model": model_name,
                "r2": float(r2_score(y_test, pred)),
                "mae": float(mean_absolute_error(y_test, pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            })
    return pd.DataFrame(rows)


def build_prediction_table(results: Dict[str, dict]) -> pd.DataFrame:
    pred = pd.DataFrame({
        "date": results["test_index"],
        "actual": results["y_test"].values,
        "pred_linear": results["linear"]["pred"],
        "pred_ridge": results["ridge"]["pred"],
        "pred_rf": results["rf"]["pred"],
    })
    return pred


def risk_signal_from_predictions(pred_df: pd.DataFrame, pred_col: str = "pred_rf") -> pd.DataFrame:
    df = pred_df.copy()
    df["pred_change_pct"] = (df[pred_col] - df["actual"]) / df["actual"]

    def direction(x):
        if x >= 0.02:
            return "上涨风险"
        if x <= -0.02:
            return "下跌风险"
        return "震荡风险"

    def level(x):
        ax = abs(x)
        if ax >= 0.05:
            return "高风险"
        if ax >= 0.02:
            return "中风险"
        return "低风险"

    def signal(x):
        if x >= 0.05:
            return "看涨高风险"
        if x >= 0.02:
            return "看涨中风险"
        if x <= -0.05:
            return "看跌高风险"
        if x <= -0.02:
            return "看跌中风险"
        return "低风险震荡"

    df["risk_direction"] = df["pred_change_pct"].apply(direction)
    df["risk_level"] = df["pred_change_pct"].apply(level)
    df["risk_signal"] = df["pred_change_pct"].apply(signal)
    df["pred_change_pct_display"] = (df["pred_change_pct"] * 100).round(2).astype(str) + "%"
    return df


def factor_by_sub_periods(df: pd.DataFrame, period_years: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X, y, feature_cols = prepare_xy(df)
    work = X.join(y)
    results_linear = []
    results_rf = []
    years = work.index.year
    for start_y in range(int(years.min()), int(years.max()) + 1, period_years):
        end_y = start_y + period_years - 1
        sub = work[(work.index.year >= start_y) & (work.index.year <= end_y)]
        if len(sub) < 24:
            continue
        y_sub = sub["y"]
        X_sub = sub[feature_cols].ffill().bfill().fillna(sub[feature_cols].median())
        scaler = StandardScaler()
        reg = LinearRegression().fit(scaler.fit_transform(X_sub), y_sub)
        coef = pd.Series(reg.coef_, index=feature_cols, name=f"{start_y}-{end_y}")
        rf = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42).fit(X_sub, y_sub)
        imp = pd.Series(rf.feature_importances_, index=feature_cols, name=f"{start_y}-{end_y}")
        results_linear.append(coef)
        results_rf.append(imp)
    linear_df = pd.DataFrame(results_linear).T if results_linear else pd.DataFrame()
    rf_df = pd.DataFrame(results_rf).T if results_rf else pd.DataFrame()
    return linear_df, rf_df


def factor_rolling_window(df: pd.DataFrame, window_months: int = 60) -> pd.DataFrame:
    X, y, feature_cols = prepare_xy(df)
    work = X.join(y)
    rows = []
    for i in range(window_months, len(work) + 1):
        sub = work.iloc[i - window_months:i]
        X_sub = sub[feature_cols].ffill().bfill().fillna(sub[feature_cols].median())
        y_sub = sub["y"]
        scaler = StandardScaler()
        reg = LinearRegression().fit(scaler.fit_transform(X_sub), y_sub)
        row = pd.Series(reg.coef_, index=feature_cols)
        row.name = sub.index[-1]
        rows.append(row)
    return pd.DataFrame(rows)


def recursive_forecast(df: pd.DataFrame, horizon: int = 12) -> pd.DataFrame:
    X, y, feature_cols = prepare_xy(df)
    rf = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42).fit(X, y)
    rmse = float(np.sqrt(mean_squared_error(y, rf.predict(X))))
    last_date = X.index[-1]
    current = X.iloc[-1].copy()
    rows = []
    last_pred = float(y.iloc[-1])
    for step in range(1, horizon + 1):
        if "y_lag1" in current.index:
            current["y_lag1"] = last_pred
        pred = float(rf.predict(pd.DataFrame([current], columns=feature_cols))[0])
        forecast_date = (last_date + pd.offsets.MonthEnd(step))
        rows.append({
            "date": forecast_date,
            "forecast": pred,
            "lower": pred - 1.0 * rmse,
            "upper": pred + 1.0 * rmse,
        })
        last_pred = pred
    out = pd.DataFrame(rows)
    out["horizon"] = np.arange(1, len(out) + 1)
    return out


def latest_market_snapshot(df: pd.DataFrame, pred_df: pd.DataFrame, risk_df: pd.DataFrame) -> Dict[str, object]:
    latest_actual = float(df["y"].dropna().iloc[-1])
    latest_date = df.index.max()
    latest_pred_row = risk_df.iloc[-1]
    return {
        "latest_actual": latest_actual,
        "latest_date": latest_date,
        "latest_test_pred": float(latest_pred_row["pred_rf"]),
        "latest_risk_level": latest_pred_row["risk_level"],
        "latest_risk_signal": latest_pred_row["risk_signal"],
        "latest_pred_change_pct": float(latest_pred_row["pred_change_pct"]),
    }


def metrics_table(results: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for model in ["linear", "ridge", "rf"]:
        rows.append({
            "模型": model,
            "R²": results[model]["r2"],
            "MAE": results[model]["mae"],
            "RMSE": results[model]["rmse"],
            "MAPE(%)": results[model]["mape"],
        })
    return pd.DataFrame(rows)


def correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include=[np.number]).copy()
    corr = numeric.corr()
    corr = corr.rename(index=_pretty_feature, columns=_pretty_feature)
    return corr


def feature_importance_table(results: Dict[str, dict], top_n: int = 10) -> pd.DataFrame:
    imp = results["rf"]["feature_importance"].head(top_n).reset_index()
    imp.columns = ["feature", "importance"]
    imp["feature_label"] = imp["feature"].map(_pretty_feature)
    return imp


def coef_table(results: Dict[str, dict], model_name: str = "linear", top_n: int = 10) -> pd.DataFrame:
    coef = results[model_name]["coef"].reset_index()
    coef.columns = ["feature", "coef"]
    coef["abs_coef"] = coef["coef"].abs()
    coef = coef.sort_values("abs_coef", ascending=False).head(top_n)
    coef["feature_label"] = coef["feature"].map(_pretty_feature)
    return coef


def risk_distribution(risk_df: pd.DataFrame) -> pd.DataFrame:
    dist = risk_df["risk_level"].value_counts().reindex(RISK_LABELS, fill_value=0).reset_index()
    dist.columns = ["risk_level", "count"]
    return dist


def period_heatmap_table(rf_period_df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    if rf_period_df.empty:
        return rf_period_df
    mean_imp = rf_period_df.mean(axis=1).sort_values(ascending=False).head(top_n)
    out = rf_period_df.loc[mean_imp.index].copy()
    out.index = [_pretty_feature(i) for i in out.index]
    return out


def rolling_feature_series(rolling_df: pd.DataFrame, feature: str) -> pd.DataFrame:
    out = rolling_df[[feature]].reset_index()
    out.columns = ["date", "coef"]
    out["feature_label"] = _pretty_feature(feature)
    return out


def recommendation_text(level: str) -> str:
    if level == "高风险":
        return "建议加强套期保值、压缩高波动暴露，并提升高频监测频率。"
    if level == "中风险":
        return "建议分阶段采购与授信，配合情景分析和止损阈值。"
    return "建议保持常规监测节奏，结合供需与美元周期持续跟踪。"
