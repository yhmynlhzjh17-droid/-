# -*- coding: utf-8 -*-
"""按不同时间段分析因子对油价的影响程度（子区间回归 + 滚动窗口）"""
import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

from model import prepare_xy


def _train_linear_one(X, y, scaler=None):
    """单次线性回归，返回系数和 scaler"""
    X = X.copy()
    X = X.ffill().bfill().fillna(X.median())
    if scaler is None:
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)
    else:
        X_sc = scaler.transform(X)
    reg = LinearRegression().fit(X_sc, y)
    return pd.Series(reg.coef_, index=X.columns), scaler


def _train_rf_one(X, y):
    """单次随机森林，返回特征重要性"""
    X = X.copy().ffill().bfill().fillna(X.median())
    rf = RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42)
    rf.fit(X, y)
    return pd.Series(rf.feature_importances_, index=X.columns)


def factor_by_sub_periods(merged, target_col='y', period_years=5):
    """
    按固定年数划分子区间，在每个子区间内拟合线性回归与随机森林，
    输出各时间段内因子系数/重要性，实现「按不同时间段因子对油价影响程度加以区分」。
    """
    X, y, feature_cols = prepare_xy(merged, target_col=target_col)
    if X.empty or y.empty:
        return None, None
    df = X.join(y)
    df = df.dropna(subset=[target_col])
    years = df.index.year
    min_y, max_y = years.min(), years.max()
    results_linear = []
    results_rf = []
    for start_y in range(min_y, max_y + 1, period_years):
        end_y = start_y + period_years - 1
        sub = df[(df.index.year >= start_y) & (df.index.year <= end_y)]
        if len(sub) < 24:  # 至少约 2 年月度
            continue
        y_sub = sub[target_col]
        X_sub = sub[feature_cols].ffill().bfill().fillna(sub[feature_cols].median())
        if X_sub.isna().any().any():
            continue
        coef, _ = _train_linear_one(X_sub, y_sub)
        coef.name = f"{start_y}-{end_y}"
        results_linear.append(coef)
        imp = _train_rf_one(X_sub, y_sub)
        imp.name = f"{start_y}-{end_y}"
        results_rf.append(imp)
    if not results_linear:
        return None, None
    linear_df = pd.DataFrame(results_linear).T
    rf_df = pd.DataFrame(results_rf).T
    return linear_df, rf_df


def factor_rolling_window(merged, target_col='y', window_months=60):
    """
    滚动窗口：在长度为 window_months 的窗口内拟合线性回归，
    输出各因子系数随时间（窗口终点）的变化，体现因子影响的时间演变。
    """
    X, y, feature_cols = prepare_xy(merged, target_col=target_col)
    if X.empty or y.empty or len(X) < window_months:
        return None
    df = X.join(y).dropna(subset=[target_col])
    coefs_list = []
    for i in range(window_months, len(df) + 1):
        win = df.iloc[i - window_months:i]
        y_win = win[target_col]
        X_win = win[feature_cols].ffill().bfill().fillna(win[feature_cols].median())
        if X_win.isna().any().any():
            continue
        coef, _ = _train_linear_one(X_win, y_win)
        coef['_end_date'] = win.index[-1]
        coefs_list.append(coef)
    if not coefs_list:
        return None
    out = pd.DataFrame(coefs_list).set_index('_end_date')
    return out


def run_and_save_period_analysis(merged, output_dir=None):
    """运行子区间 + 滚动分析并保存到 CSV；返回 (linear_by_period, rf_by_period, rolling_coefs)。"""
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))
    linear_df, rf_df = factor_by_sub_periods(merged, period_years=5)
    rolling = factor_rolling_window(merged, window_months=60)
    if linear_df is not None:
        linear_df.to_csv(os.path.join(output_dir, "factor_coef_by_period.csv"), encoding='utf-8-sig')
    if rf_df is not None:
        rf_df.to_csv(os.path.join(output_dir, "factor_importance_by_period.csv"), encoding='utf-8-sig')
    if rolling is not None:
        rolling.to_csv(os.path.join(output_dir, "factor_coef_rolling.csv"), encoding='utf-8-sig')
    return linear_df, rf_df, rolling
