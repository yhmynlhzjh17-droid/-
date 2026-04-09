# -*- coding: utf-8 -*-
"""原油价格因子模型：线性回归 + Ridge + 随机森林 + XGBoost（可选），多环境预测"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

def prepare_xy(merged, target_col='y', max_missing_ratio=0.5, use_lag_y=True):
    """准备 X, y：剔除 y 缺失行，对 X 做缺失填充与标准化前用的列筛选。use_lag_y=True 时保留 y_lag1 作为特征。"""
    df = merged.copy()
    drop_cols = [target_col]
    if use_lag_y and 'y_lag1' in df.columns:
        drop_cols.append('y_lag1')
    df = df.dropna(subset=drop_cols)
    y = df[target_col]
    exclude = [target_col]
    feature_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    if use_lag_y and 'y_lag1' in df.columns:
        feature_cols = [c for c in feature_cols if c == 'y_lag1'] + [c for c in feature_cols if c != 'y_lag1']
    # 剔除缺失过多的列
    keep = [c for c in feature_cols if df[c].notna().mean() >= (1 - max_missing_ratio)]
    if not keep:
        keep = feature_cols
    X = df[keep].copy()
    # 前向填充 + 列均值填充剩余缺失
    X = X.ffill().bfill()
    if X.isna().any().any():
        X = X.fillna(X.median())
    return X, y, keep

def train_linear(X_train, y_train, X_test, y_test):
    """线性回归 + 标准化"""
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)
    reg = LinearRegression().fit(X_tr, y_train)
    y_pred = reg.predict(X_te)
    coef = pd.Series(reg.coef_, index=X_train.columns)
    return {
        'model': reg,
        'scaler': scaler,
        'y_pred': y_pred,
        'coef': coef,
        'r2': r2_score(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
    }

def train_ridge(X_train, y_train, X_test, y_test, alpha=1.0):
    """Ridge 回归：正则化线性模型，在共线性下更稳定"""
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)
    reg = Ridge(alpha=alpha, random_state=42).fit(X_tr, y_train)
    y_pred = reg.predict(X_te)
    coef = pd.Series(reg.coef_, index=X_train.columns)
    return {
        'model': reg,
        'scaler': scaler,
        'y_pred': y_pred,
        'coef': coef,
        'r2': r2_score(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
    }


def train_rf(X_train, y_train, X_test, y_test, n_estimators=100, max_depth=10):
    """随机森林"""
    rf = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    imp = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    return {
        'model': rf,
        'y_pred': y_pred,
        'feature_importance': imp,
        'r2': r2_score(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
    }


def train_xgboost(X_train, y_train, X_test, y_test, n_estimators=100, max_depth=6):
    """XGBoost 回归：梯度提升树，在不同市场环境下往往表现稳健"""
    if not HAS_XGB:
        return None
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)
    mdl = xgb.XGBRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    mdl.fit(X_tr, y_train)
    y_pred = mdl.predict(X_te)
    imp = pd.Series(mdl.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    return {
        'model': mdl,
        'scaler': scaler,
        'y_pred': y_pred,
        'feature_importance': imp,
        'r2': r2_score(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
    }

def run_time_series_cv(merged, target_col='y', n_splits=5):
    """按时间顺序划分训练/测试，做交叉验证（线性、Ridge、RF、可选 XGBoost）"""
    X, y, feature_cols = prepare_xy(merged, target_col=target_col)
    if X.empty or y.empty:
        return None, None, None
    tscv = TimeSeriesSplit(n_splits=n_splits)
    linear_results, ridge_results, rf_results = [], [], []
    xgb_results = [] if HAS_XGB else None
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        linear_results.append(train_linear(X_train, y_train, X_test, y_test))
        ridge_results.append(train_ridge(X_train, y_train, X_test, y_test))
        rf_results.append(train_rf(X_train, y_train, X_test, y_test))
        if HAS_XGB:
            xgb_res = train_xgboost(X_train, y_train, X_test, y_test)
            if xgb_res is not None:
                xgb_results.append(xgb_res)
    return {
        'linear': linear_results,
        'ridge': ridge_results,
        'rf': rf_results,
        'xgb': xgb_results,
        'feature_cols': feature_cols,
    }

def train_final(merged, target_col='y', test_ratio=0.2):
    """最终模型：按时间最后 test_ratio 做测试集，多模型（线性、Ridge、RF、XGBoost）便于不同环境下择优"""
    X, y, feature_cols = prepare_xy(merged, target_col=target_col)
    if X.empty or y.empty:
        return None
    n = len(X)
    cut = int(n * (1 - test_ratio))
    X_train, X_test = X.iloc[:cut], X.iloc[cut:]
    y_train, y_test = y.iloc[:cut], y.iloc[cut:]
    res = {
        'linear': train_linear(X_train, y_train, X_test, y_test),
        'ridge': train_ridge(X_train, y_train, X_test, y_test),
        'rf': train_rf(X_train, y_train, X_test, y_test),
        'feature_cols': feature_cols,
        'y_test': y_test,
        'X_test': X_test,
    }
    if HAS_XGB:
        xgb_res = train_xgboost(X_train, y_train, X_test, y_test)
        if xgb_res is not None:
            res['xgb'] = xgb_res
    return res
