# -*- coding: utf-8 -*-
from pathlib import Path
import analytics

out = Path(__file__).resolve().parent / "data"
merged = analytics.load_merged()
results = analytics.train_models(merged)
pred = analytics.build_prediction_table(results)
risk = analytics.risk_signal_from_predictions(pred)
future = analytics.recursive_forecast(merged, horizon=12)
lin_period, rf_period = analytics.factor_by_sub_periods(merged)
rolling = analytics.factor_rolling_window(merged)
metrics = analytics.metrics_table(results)

pred.to_csv(out / "predictions_demo.csv", index=False, encoding="utf-8-sig")
risk.to_csv(out / "risk_signals_demo.csv", index=False, encoding="utf-8-sig")
future.to_csv(out / "future_forecast_demo.csv", index=False, encoding="utf-8-sig")
metrics.to_csv(out / "metrics_demo.csv", index=False, encoding="utf-8-sig")
if not lin_period.empty:
    lin_period.to_csv(out / "factor_coef_by_period_demo.csv", encoding="utf-8-sig")
if not rf_period.empty:
    rf_period.to_csv(out / "factor_importance_by_period_demo.csv", encoding="utf-8-sig")
if not rolling.empty:
    rolling.to_csv(out / "factor_coef_rolling_demo.csv", encoding="utf-8-sig")
print("演示数据已更新。")
