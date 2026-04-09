# -*- coding: utf-8 -*-
"""花旗杯原油价格因子模型主程序：数据加载、多模型预测、时间段因子分析"""
import os
import sys
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

from config import PATHS, CUTOFF_YEAR, START_YEAR
from data_loader import load_all_and_merge
from model import run_time_series_cv, train_final, prepare_xy

def main():
    print("=" * 60)
    print("花旗杯原油价格因子模型")
    print("=" * 60)

    # 1. 加载并合并数据
    print("\n[1] 加载并合并多源数据（月度对齐）...")
    try:
        merged = load_all_and_merge()
    except Exception as e:
        print(f"数据加载失败: {e}")
        import traceback
        traceback.print_exc()
        return
    print(f"    合并后样本量: {len(merged)} 行, 列: {list(merged.columns)}")
    merged.to_csv(os.path.join(BASE_DIR, "merged_monthly_data.csv"), encoding='utf-8-sig')
    print("    已保存 merged_monthly_data.csv")

    # 1b. 按不同时间段因子影响程度区分（①）
    print("\n[1b] 按时间段因子影响分析（子区间 + 滚动）...")
    try:
        from factor_by_period import run_and_save_period_analysis
        run_and_save_period_analysis(merged, output_dir=BASE_DIR)
        print("    已保存 factor_coef_by_period.csv, factor_importance_by_period.csv, factor_coef_rolling.csv")
    except Exception as e:
        print("    时间段分析跳过: " + str(e))

    # 2. 准备 X,y
    X, y, feature_cols = prepare_xy(merged, target_col='y')
    print(f"\n[2] 有效特征数: {len(feature_cols)}")

    # 3. 时间序列交叉验证（多模型 ②）
    print("\n[3] 时间序列 5 折交叉验证（多模型）...")
    cv = run_time_series_cv(merged, target_col='y', n_splits=5)
    if cv and cv.get('linear'):
        for name in ['linear', 'ridge', 'rf', 'xgb']:
            lst = cv.get(name)
            if not lst:
                continue
            r2s = [r['r2'] for r in lst]
            print(f"    {name} CV R2: {np.mean(r2s):.4f} (+/- {np.std(r2s):.4f})")

    # 4. 最终模型（多模型 ②）
    print("\n[4] 最终模型（训练集 80% / 测试集 20%）...")
    res = train_final(merged, target_col='y', test_ratio=0.2)
    if res is None:
        print("    最终模型训练失败")
        return
    lin = res['linear']
    ridge = res['ridge']
    rf = res['rf']
    print("\n  --- 线性回归（测试集）---")
    print(f"      R2 = {lin['r2']:.4f}, MAE = {lin['mae']:.4f}, RMSE = {lin['rmse']:.4f}")
    print("  --- Ridge（测试集）---")
    print(f"      R2 = {ridge['r2']:.4f}, MAE = {ridge['mae']:.4f}, RMSE = {ridge['rmse']:.4f}")
    print("  --- 随机森林（测试集）---")
    print(f"      R2 = {rf['r2']:.4f}, MAE = {rf['mae']:.4f}, RMSE = {rf['rmse']:.4f}")
    if res.get('xgb'):
        print("  --- XGBoost（测试集）---")
        print(f"      R2 = {res['xgb']['r2']:.4f}, MAE = {res['xgb']['mae']:.4f}, RMSE = {res['xgb']['rmse']:.4f}")
    print("      特征重要性（RF 前 8）:")
    for name, imp in rf['feature_importance'].head(8).items():
        print(f"        {name}: {imp:.4f}")

    # 5. 保存结果摘要与预测
    summary = []
    summary.append("花旗杯原油价格因子模型 - 运行摘要")
    summary.append("=" * 50)
    summary.append(f"样本区间: {merged.index.min()} ~ {merged.index.max()}")
    summary.append(f"特征数: {len(feature_cols)}")
    for model_name in ['linear', 'ridge', 'rf', 'xgb']:
        m = res.get(model_name)
        if m and 'r2' in m:
            summary.append(f"{model_name}（测试集）: R2={m['r2']:.4f}, MAE={m['mae']:.4f}, RMSE={m['rmse']:.4f}")
    summary.append("")
    summary.append("线性回归系数:")
    for name in lin['coef'].abs().sort_values(ascending=False).index:
        summary.append(f"  {name}: {lin['coef'][name]:.4f}")
    summary.append("随机森林特征重要性:")
    for name, imp in rf['feature_importance'].items():
        summary.append(f"  {name}: {imp:.4f}")
    with open(os.path.join(BASE_DIR, "model_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary))
    print("\n    已保存 model_summary.txt")

    y_test = res['y_test']
    pred_df = pd.DataFrame({'actual': y_test, 'pred_linear': lin['y_pred'], 'pred_ridge': ridge['y_pred'], 'pred_rf': rf['y_pred']}, index=y_test.index)
    if res.get('xgb'):
        pred_df['pred_xgb'] = res['xgb']['y_pred']
    pred_df.to_csv(os.path.join(BASE_DIR, "predictions.csv"), encoding='utf-8-sig')
    print("    已保存 predictions.csv")

    print("\n" + "=" * 60)
    print("运行完成。")
    print("=" * 60)

if __name__ == "__main__":
    main()
