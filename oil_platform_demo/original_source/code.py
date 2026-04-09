# -*- coding: utf-8 -*-
"""基于油价预测结果生成风险信号：高风险/中风险/低风险"""

import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def generate_risk_signal(
    pred_file= r"C:\Users\ROG\Desktop\predictions.csv",
    output_file="risk_signals.csv",
    pred_col="pred_rf"
):
    """
    基于预测结果生成风险信号

    参数：
    pred_file: 预测结果文件，默认 predictions.csv
    output_file: 输出信号文件
    pred_col: 使用哪个模型预测值生成信号，可选 pred_linear / pred_ridge / pred_rf / pred_xgb
    """

    path = os.path.join(BASE_DIR, pred_file)
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到预测文件: {path}")

    df = pd.read_csv(path)
    if "date" not in df.columns:
        raise ValueError("predictions.csv 中必须包含 date 列")
    if "actual" not in df.columns:
        raise ValueError("predictions.csv 中必须包含 actual 列")
    if pred_col not in df.columns:
        raise ValueError(f"predictions.csv 中不存在列: {pred_col}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values("date").reset_index(drop=True)

    # 计算预测变化率：预测值相对当期实际值的变化幅度
    df["pred_change_pct"] = (df[pred_col] - df["actual"]) / df["actual"]

    # 定义风险方向
    def get_direction(x):
        if x >= 0.02:
            return "上涨风险"
        elif x <= -0.02:
            return "下跌风险"
        else:
            return "震荡风险"

    # 定义风险等级
    def get_level(x):
        ax = abs(x)
        if ax >= 0.05:
            return "高风险"
        elif ax >= 0.02:
            return "中风险"
        else:
            return "低风险"

    # 最终信号
    def get_signal(x):
        if x >= 0.05:
            return "看涨高风险"
        elif x >= 0.02:
            return "看涨中风险"
        elif x <= -0.05:
            return "看跌高风险"
        elif x <= -0.02:
            return "看跌中风险"
        else:
            return "低风险震荡"

    df["risk_direction"] = df["pred_change_pct"].apply(get_direction)
    df["risk_level"] = df["pred_change_pct"].apply(get_level)
    df["risk_signal"] = df["pred_change_pct"].apply(get_signal)

    # 百分比格式展示
    df["pred_change_pct_pct"] = (df["pred_change_pct"] * 100).round(2).astype(str) + "%"

    out_cols = [
        "date", "actual", pred_col,
        "pred_change_pct", "pred_change_pct_pct",
        "risk_direction", "risk_level", "risk_signal"
    ]

    out_path = os.path.join(BASE_DIR, output_file)
    df[out_cols].to_csv(out_path, index=False, encoding="utf-8-sig")

    print("=" * 60)
    print("风险信号生成完成")
    print(f"输入文件: {pred_file}")
    print(f"使用预测列: {pred_col}")
    print(f"输出文件: {output_file}")
    print("=" * 60)

    print("\n最近10条风险信号：")
    print(df[out_cols].tail(10).to_string(index=False))

    return df[out_cols]


if __name__ == "__main__":
    generate_risk_signal(pred_file="predictions.csv", output_file="risk_signals.csv", pred_col="pred_rf")