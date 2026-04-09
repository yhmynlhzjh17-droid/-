# 花旗杯油价风险智能决策平台（演示版）

这个版本是基于你上传的源码与结果数据整理出的 **可运行展示平台**，适合：
- 比赛答辩演示
- 项目路演
- 本地平台截图与录屏
- 后续二次开发

## 包含内容
- `app.py`：Streamlit 可视化平台入口
- `analytics.py`：模型训练、风险信号、因子分析与未来预测逻辑
- `data/merged_monthly_data.csv`：月度合并数据
- `data/predictions.csv`：原始测试集预测结果
- `original_source/`：你上传的原始 Python 源代码备份

## 平台模块
1. 平台总览
2. 模型预测
3. 因子分析
4. 风险预警
5. 未来预测
6. 数据与下载

## 本地运行方法
建议使用 Python 3.10+

```bash
pip install -r requirements.txt
streamlit run app.py
```

浏览器会自动打开本地地址；如果没有自动打开，可手动访问终端提示的 `localhost` 地址。

## 说明
- 这个版本优先保证 **可展示、可答辩、可运行**。
- 由于你上传的压缩包中没有完整原始 Excel 数据目录，也没有现成前端页面，因此本平台默认基于已有 `merged_monthly_data.csv` 和 `predictions.csv` 生成演示结果。
- “未来预测”模块使用的是演示型递归外推逻辑，适合比赛展示，不应直接当作正式生产预测系统。

## 后续可继续扩展
- 接入完整原始数据目录，恢复 `main.py` 全流程训练
- 改成 Flask / FastAPI + Vue / React 的部署版架构
- 增加登录、权限、数据库与 API 接口
- 增加银行版 / 企业版 / 研究版三套视图
