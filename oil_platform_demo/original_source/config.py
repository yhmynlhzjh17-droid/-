# -*- coding: utf-8 -*-
"""项目路径与常量配置"""
import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 各数据目录
PATHS = {
    "spot_price": os.path.join(BASE_DIR, "被解释变量", "原油现货价格.xlsx"),
    "futures_price": os.path.join(BASE_DIR, "期货价格【一个市场预期价格，一个包含了各类信息在内的价格】", "原油期货结算价.xlsx"),
    "demand": {
        "real_activity": os.path.join(BASE_DIR, "需求侧", "全球真实经济活动指数.xlsx"),
        "chemical_demand": os.path.join(BASE_DIR, "需求侧", "化工需求占比（需计算）.xls"),
        "cpi": os.path.join(BASE_DIR, "需求侧", "原油CPI.xls"),
        "industrial_production": os.path.join(BASE_DIR, "需求侧", "美国工业生产指数.xlsx"),
        "chicago_fed": os.path.join(BASE_DIR, "需求侧", "芝加哥联储活动指数.xlsx"),
    },
    "supply": {
        "crude_production": os.path.join(BASE_DIR, "供给侧变量", "原油产量（全美国）.xls"),
        "eia_inventory": os.path.join(BASE_DIR, "供给侧变量", "EIA原油周度库存数据", "PET_STOC_WSTK_DCU_NUS_W.xls"),
        "gpr": os.path.join(BASE_DIR, "供给侧变量", "gpr地缘政治日度指数.xls"),
        "shale": os.path.join(BASE_DIR, "供给侧变量", "页岩油生产.xlsx"),
        "hydrogen": os.path.join(BASE_DIR, "供给侧变量", "氢气生产数据，越多越抗拒石油生产，负向.xlsx"),
    },
    "macro": {
        "gdp": os.path.join(BASE_DIR, "宏观变量", "实际GDP增长.xls"),
        "google": os.path.join(BASE_DIR, "宏观变量", "Google指数（石油危机）.xlsx"),
        "vix": os.path.join(BASE_DIR, "宏观变量", "VIX.xlsx"),
    },
    "covid": os.path.join(BASE_DIR, "三四部分数据", "owid-covid-data.csv"),
    "cftc": os.path.join(BASE_DIR, "情感预期与债务周期", "情感预期", "预期一致性", "CFTC持仓数据.csv"),
    "cboe_ovx": os.path.join(BASE_DIR, "情感预期与债务周期", "情感预期", "新闻情感倾向", "CBOE原油波动率指数.csv"),
    "treasury10y": os.path.join(BASE_DIR, "情感预期与债务周期", "融资成本", "美国10年期国债.csv"),
    "fed_funds": os.path.join(BASE_DIR, "情感预期与债务周期", "融资成本", "美联储政策利率.csv"),
    "energy_high_yield": os.path.join(BASE_DIR, "情感预期与债务周期", "融资成本", "融资成本关键指标—能源高收益债收益率.csv"),
    "currency_system": os.path.join(BASE_DIR, "全球治理与软实力视角", "货币体系", "非美元结算占比",
        "货币体系指标（包含非美元货币在全球储备支付中的份额、人民币国际化指数、欧元份额、货币体系多元化指数）.csv"),
    "dollar_index": os.path.join(BASE_DIR, "全球治理与软实力视角", "货币体系", "美元指数", "美元指数.csv"),
    "africa_energy": os.path.join(BASE_DIR, "全球治理与软实力视角", "区域一体化", "非洲能源合作指标.csv"),
    "clean_energy_innovation": os.path.join(BASE_DIR, "全球治理与软实力视角", "软实力", "能源技术话语权", "清洁能源创新指数.csv"),
    "government_debt_raw": os.path.join(BASE_DIR, "情感预期与债务周期", "债务周期", "产油国政府债务率", "产油国政府债务—原数据", "API_GC.DOD.TOTL.GD.ZS_DS2_en_csv_v2_381.csv"),
    "energy_company_spread": os.path.join(BASE_DIR, "情感预期与债务周期", "债务周期", "原油企业资产负债率", "能源公司债利差.csv"),
}

# 样本时间范围：剔除2026年及以后（说明文档要求）
CUTOFF_YEAR = 2026
START_YEAR = 2005  # 多数因子从2000年代起较完整
