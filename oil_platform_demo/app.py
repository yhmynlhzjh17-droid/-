# -*- coding: utf-8 -*-
from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from analytics import (
    load_merged,
    load_predictions,
    train_models,
    time_series_cv,
    build_prediction_table,
    risk_signal_from_predictions,
    factor_by_sub_periods,
    factor_rolling_window,
    recursive_forecast,
    latest_market_snapshot,
    metrics_table,
    correlation_table,
    feature_importance_table,
    coef_table,
    risk_distribution,
    period_heatmap_table,
    rolling_feature_series,
    recommendation_text,
)

st.set_page_config(page_title="花旗杯油价智能决策平台", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
.metric-card {background: #f6f8fb; padding: 16px; border-radius: 18px; border: 1px solid #e7ebf3;}
.small-note {color: #5f6b7a; font-size: 0.92rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def get_all():
    merged = load_merged()
    pred_existing = load_predictions()
    results = train_models(merged)
    pred = build_prediction_table(results)
    risk = risk_signal_from_predictions(pred)
    cv = time_series_cv(merged)
    linear_period, rf_period = factor_by_sub_periods(merged)
    rolling = factor_rolling_window(merged)
    future = recursive_forecast(merged, horizon=12)
    snapshot = latest_market_snapshot(merged, pred, risk)
    metrics = metrics_table(results)
    corr = correlation_table(merged)
    imp = feature_importance_table(results)
    coef = coef_table(results)
    risk_dist = risk_distribution(risk)
    heat = period_heatmap_table(rf_period)
    return {
        "merged": merged,
        "pred": pred,
        "risk": risk,
        "cv": cv,
        "linear_period": linear_period,
        "rf_period": rf_period,
        "rolling": rolling,
        "future": future,
        "snapshot": snapshot,
        "metrics": metrics,
        "corr": corr,
        "importance": imp,
        "coef": coef,
        "risk_dist": risk_dist,
        "pred_existing": pred_existing,
        "feature_cols": results["feature_cols"],
    }

bundle = get_all()
merged = bundle["merged"]
pred = bundle["pred"]
risk = bundle["risk"]
future = bundle["future"]
metrics = bundle["metrics"]

st.title("花旗杯油价风险智能决策平台")
st.caption("基于现有源码与结果数据整理的演示版平台：覆盖模型对比、因子分析、风险预警与未来预测。")

page = st.sidebar.radio(
    "导航",
    ["平台总览", "模型预测", "因子分析", "风险预警", "未来预测", "数据与下载"],
)

with st.sidebar:
    st.markdown("---")
    st.markdown("**演示口径**")
    st.markdown("- 数据频率：月度")
    st.markdown("- 样本区间：2005-01 至 2025-12")
    st.markdown("- 默认风险模型：随机森林")
    st.markdown("- 未来预测：递归外推演示")

if page == "平台总览":
    snap = bundle["snapshot"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("最新样本油价", f"{snap['latest_actual']:.2f} USD/bbl")
    c2.metric("最新风险等级", snap["latest_risk_level"])
    c3.metric("最近一期预测偏离", f"{snap['latest_pred_change_pct']*100:.2f}%")
    c4.metric("样本覆盖月份", f"{len(merged)}")

    left, right = st.columns([1.5, 1])
    with left:
        hist = merged.reset_index()[["date", "y"]]
        fig = px.line(hist, x="date", y="y", title="原油现货价格历史走势")
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("### 当前状态")
        st.markdown(f"**最近风险信号：** {snap['latest_risk_signal']}")
        st.markdown(f"**评估建议：** {recommendation_text(snap['latest_risk_level'])}")
        st.markdown("### 产品定位")
        st.markdown(
            "本平台面向银行、能源企业与研究部门，提供从价格预测、因子解释到风险预警的闭环决策支持。"
        )
        st.markdown("### 主要模块")
        st.markdown("- 多模型预测对比\n- 因子机制识别\n- 风险分层预警\n- 3/6/12期未来预测")

    st.markdown("### 模型表现概览")
    st.dataframe(metrics, use_container_width=True, hide_index=True)

    cv_summary = bundle["cv"].groupby("model")[["r2", "mae", "rmse"]].mean().reset_index()
    fig_cv = px.bar(cv_summary, x="model", y="r2", title="时间序列交叉验证平均 R²")
    st.plotly_chart(fig_cv, use_container_width=True)

elif page == "模型预测":
    st.subheader("实际值与多模型预测对比")
    show_df = pred.copy()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=show_df["date"], y=show_df["actual"], mode="lines", name="实际值"))
    fig.add_trace(go.Scatter(x=show_df["date"], y=show_df["pred_linear"], mode="lines", name="线性回归"))
    fig.add_trace(go.Scatter(x=show_df["date"], y=show_df["pred_ridge"], mode="lines", name="Ridge"))
    fig.add_trace(go.Scatter(x=show_df["date"], y=show_df["pred_rf"], mode="lines", name="随机森林"))
    fig.update_layout(height=470, title="测试集预测对比")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 测试集指标")
        st.dataframe(metrics, use_container_width=True, hide_index=True)
    with col2:
        pred_long = show_df.melt(id_vars="date", value_vars=["pred_linear", "pred_ridge", "pred_rf"], var_name="model", value_name="pred")
        pred_long = pred_long.merge(show_df[["date", "actual"]], on="date")
        pred_long["abs_error"] = (pred_long["pred"] - pred_long["actual"]).abs()
        err = pred_long.groupby("model", as_index=False)["abs_error"].mean()
        fig_err = px.bar(err, x="model", y="abs_error", title="平均绝对误差对比")
        st.plotly_chart(fig_err, use_container_width=True)

    st.markdown("### 线性模型核心系数")
    coef = bundle["coef"]
    fig_coef = px.bar(coef.sort_values("coef"), x="coef", y="feature_label", orientation="h", title="线性回归系数（按绝对值前10）")
    st.plotly_chart(fig_coef, use_container_width=True)

elif page == "因子分析":
    st.subheader("因子机制与时间异质性")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 随机森林特征重要性")
        imp = bundle["importance"]
        fig_imp = px.bar(imp.sort_values("importance"), x="importance", y="feature_label", orientation="h", title="特征重要性前10")
        st.plotly_chart(fig_imp, use_container_width=True)
    with col2:
        st.markdown("### 因子相关性热力图")
        corr = bundle["corr"]
        fig_corr = px.imshow(corr, aspect="auto", title="数值变量相关矩阵")
        fig_corr.update_layout(height=520)
        st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown("### 分阶段因子影响强度")
    heat = bundle["rf_period"]
    if heat is not None and not heat.empty:
        heat_show = bundle["rf_period"].copy()
        heat_show.index = [x for x in heat_show.index]
        heat2 = bundle["rf_period"]
        heat2 = bundle["rf_period"].copy()
        heat2.index = [x for x in heat2.index]
        heat_df = bundle["rf_period"].copy()
        heat_df.index = [x for x in heat_df.index]
        heat_df = bundle["rf_period"].copy()
        heat_df.index = [x for x in heat_df.index]
        heat_plot = bundle["rf_period"].copy()
        mean_imp = heat_plot.mean(axis=1).sort_values(ascending=False).head(8).index
        heat_plot = heat_plot.loc[mean_imp]
        fig_heat = px.imshow(heat_plot, aspect="auto", title="5年子区间特征重要性热力图")
        st.plotly_chart(fig_heat, use_container_width=True)
    else:
        st.info("当前数据不足以生成分阶段热力图。")

    st.markdown("### 滚动窗口系数演变")
    feature = st.selectbox("选择因子", bundle["feature_cols"], index=0)
    rolling = bundle["rolling"]
    if rolling is not None and not rolling.empty and feature in rolling.columns:
        roll_df = rolling_feature_series(rolling, feature)
        fig_roll = px.line(roll_df, x="date", y="coef", title=f"{feature} 滚动系数变化")
        st.plotly_chart(fig_roll, use_container_width=True)

elif page == "风险预警":
    st.subheader("风险信号识别")
    latest = risk.iloc[-1]
    a, b, c = st.columns(3)
    a.metric("最新信号", latest["risk_signal"])
    b.metric("最新风险等级", latest["risk_level"])
    c.metric("预测偏离幅度", latest["pred_change_pct_display"])

    left, right = st.columns([1.4, 1])
    with left:
        risk_plot = risk.copy()
        risk_plot["risk_score"] = risk_plot["risk_level"].map({"低风险": 1, "中风险": 2, "高风险": 3})
        fig_risk = px.line(risk_plot, x="date", y="risk_score", markers=True, title="风险等级时间序列")
        fig_risk.update_yaxes(tickvals=[1, 2, 3], ticktext=["低", "中", "高"])
        st.plotly_chart(fig_risk, use_container_width=True)
    with right:
        dist = bundle["risk_dist"]
        fig_dist = px.pie(dist, names="risk_level", values="count", title="风险等级分布")
        st.plotly_chart(fig_dist, use_container_width=True)

    st.markdown("### 风险信号明细")
    show_cols = ["date", "actual", "pred_rf", "pred_change_pct_display", "risk_direction", "risk_level", "risk_signal"]
    st.dataframe(risk[show_cols].sort_values("date", ascending=False), use_container_width=True, hide_index=True)

elif page == "未来预测":
    st.subheader("未来 3 / 6 / 12 期预测")
    horizon = st.slider("预测期数（月）", min_value=3, max_value=12, value=6)
    forecast = future.head(horizon)
    fig_fc = go.Figure()
    hist = merged.reset_index()[["date", "y"]].tail(36)
    fig_fc.add_trace(go.Scatter(x=hist["date"], y=hist["y"], mode="lines", name="历史油价"))
    fig_fc.add_trace(go.Scatter(x=forecast["date"], y=forecast["forecast"], mode="lines+markers", name="未来预测"))
    fig_fc.add_trace(go.Scatter(x=forecast["date"], y=forecast["upper"], mode="lines", line=dict(dash="dash"), name="上界"))
    fig_fc.add_trace(go.Scatter(x=forecast["date"], y=forecast["lower"], mode="lines", line=dict(dash="dash"), name="下界", fill='tonexty'))
    fig_fc.update_layout(height=480, title="递归预测区间（演示版）")
    st.plotly_chart(fig_fc, use_container_width=True)

    st.markdown("### 预测结果表")
    st.dataframe(forecast, use_container_width=True, hide_index=True)
    st.markdown("<div class='small-note'>说明：未来预测模块基于当前可用源码做递归外推，默认保持外生因子在最新水平，仅更新滞后油价项，适合演示平台逻辑，不应替代正式生产级预测。</div>", unsafe_allow_html=True)

elif page == "数据与下载":
    st.subheader("数据文件与结果下载")
    st.markdown("### 原始与派生数据")
    st.write(f"merged_monthly_data.csv：{merged.shape[0]} 行 × {merged.shape[1]} 列")
    st.write(f"predictions.csv（重算）：{pred.shape[0]} 行 × {pred.shape[1]} 列")
    st.write(f"risk_signals（派生）：{risk.shape[0]} 行 × {risk.shape[1]} 列")

    c1, c2, c3 = st.columns(3)
    c1.download_button("下载 merged_monthly_data.csv", merged.reset_index().to_csv(index=False).encode("utf-8-sig"), file_name="merged_monthly_data.csv")
    c2.download_button("下载 predictions_demo.csv", pred.to_csv(index=False).encode("utf-8-sig"), file_name="predictions_demo.csv")
    c3.download_button("下载 risk_signals_demo.csv", risk.to_csv(index=False).encode("utf-8-sig"), file_name="risk_signals_demo.csv")

    st.markdown("### 数据预览")
    choice = st.selectbox("选择查看的数据表", ["merged_monthly_data", "predictions_demo", "risk_signals_demo"]) 
    if choice == "merged_monthly_data":
        st.dataframe(merged.reset_index(), use_container_width=True, hide_index=True)
    elif choice == "predictions_demo":
        st.dataframe(pred, use_container_width=True, hide_index=True)
    else:
        st.dataframe(risk, use_container_width=True, hide_index=True)
