# -*- coding: utf-8 -*-
"""数据加载与预处理：统一频率为月度，对齐时间范围"""
import os
import pandas as pd
import numpy as np
from config import PATHS, CUTOFF_YEAR, START_YEAR

def safe_read_excel(path, sheet_name=0):
    """安全读取 Excel，支持 xls/xlsx"""
    if not os.path.exists(path):
        return None
    try:
        if path.endswith('.xls'):
            return pd.read_excel(path, sheet_name=sheet_name, engine='xlrd')
        return pd.read_excel(path, sheet_name=sheet_name, engine='openpyxl')
    except Exception as e:
        print(f"读取失败 {path}: {e}")
        return None

def parse_date_col(df):
    """尝试将第一列或常见日期列转为 datetime"""
    for col in ['Date', 'date', 'observation_date', 'Report_Date', 'Year_Quarter', '时间', '日期']:
        if col in df.columns:
            s = pd.to_datetime(df[col], errors='coerce')
            if s.notna().sum() > 0:
                return s
    # 第一列
    if len(df.columns) > 0:
        s = pd.to_datetime(df.iloc[:, 0], errors='coerce')
        if s.notna().sum() > 0:
            return s
    return None

def to_monthly_end(dt_series):
    """转为月末日期"""
    return pd.to_datetime(dt_series).dt.to_period('M').dt.to_timestamp('M')

def load_spot_price():
    """被解释变量：原油现货价格（支持带元数据行的 Excel）"""
    path = PATHS['spot_price']
    if not os.path.exists(path):
        return None
    try:
        engine = 'openpyxl' if path.endswith('.xlsx') else 'xlrd'
        df_raw = pd.read_excel(path, header=None, engine=engine)
        # 找第一列中第一个可解析为日期的行
        first_dt_row = None
        for i in range(min(20, len(df_raw))):
            v = df_raw.iloc[i, 0]
            try:
                t = pd.to_datetime(v)
                if pd.notna(t) and t.year >= 1990 and t.year <= 2030:
                    first_dt_row = i
                    break
            except Exception:
                pass
        if first_dt_row is not None:
            df = df_raw.iloc[first_dt_row:].copy()
            df.columns = ['date'] + [f'col_{j}' for j in range(1, len(df.columns))]
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            # 取第一个数值列作为价格（通常是英国/布伦特）
            for c in df.columns:
                if c == 'date':
                    continue
                if pd.api.types.is_numeric_dtype(df[c]) or df[c].dtype == object:
                    s = pd.to_numeric(df[c], errors='coerce')
                    if s.notna().sum() > 100:
                        df['spot_price'] = s
                        break
            if 'spot_price' not in df.columns:
                return None
            out = df[['date', 'spot_price']].dropna(subset=['spot_price', 'date'])
            out = out.set_index('date').sort_index()
            monthly = out.resample('M').last()
            monthly = monthly[monthly.index.year < CUTOFF_YEAR]
            return monthly
        # 否则按常规表头读取
        df = safe_read_excel(path)
        if df is None or df.empty:
            return None
        dt = parse_date_col(df)
        if dt is None:
            return None
        value_cols = [c for c in df.columns if c != df.columns[0] and pd.api.types.is_numeric_dtype(df[c])]
        if not value_cols:
            value_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not value_cols:
            return None
        out = pd.DataFrame({'date': dt, 'spot_price': df[value_cols[0]].values})
        out = out.dropna(subset=['spot_price'])
        out['date'] = pd.to_datetime(out['date'])
        out = out.set_index('date').sort_index()
        monthly = out.resample('M').last()
        monthly = monthly[monthly.index.year < CUTOFF_YEAR]
        return monthly
    except Exception as e:
        print(f"load_spot_price 异常: {e}")
        return None

def load_futures_price():
    """期货价格（本地 Excel）"""
    df = safe_read_excel(PATHS['futures_price'])
    if df is None or df.empty:
        return None
    dt = parse_date_col(df)
    if dt is None:
        return None
    value_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not value_cols:
        return None
    out = pd.DataFrame({'date': dt, 'futures_price': df[value_cols[0]].values})
    out = out.dropna(subset=['futures_price'])
    out['date'] = pd.to_datetime(out['date'])
    out = out.set_index('date').sort_index()
    monthly = out.resample('M').last()
    monthly = monthly[monthly.index.year < CUTOFF_YEAR]
    return monthly

def load_dollar_index():
    """美元指数 CSV"""
    path = PATHS['dollar_index']
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    col = [c for c in df.columns if 'DTWEX' in str(c) or 'dollar' in str(c).lower() or df[c].dtype in [np.float64, np.int64]]
    if not col:
        col = df.columns[-1]
    else:
        col = col[0]
    date_col = 'observation_date' if 'observation_date' in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df = df.dropna(subset=[date_col, col])
    df = df.set_index(date_col)[[col]].rename(columns={col: 'dollar_index'})
    df = df.sort_index()
    monthly = df.resample('M').last()
    monthly = monthly[monthly.index.year < CUTOFF_YEAR]
    return monthly

def load_cftc():
    """CFTC 持仓：NonCommercial_Net, Commercial_Net, Concentration_Index"""
    path = PATHS['cftc']
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    date_col = 'Report_Date' if 'Report_Date' in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    cols = ['NonCommercial_Net', 'Commercial_Net', 'Concentration_Index']
    exist = [c for c in cols if c in df.columns]
    if not exist:
        return None
    df = df[[date_col] + exist].dropna()
    df = df.set_index(date_col).sort_index()
    monthly = df.resample('M').last()
    monthly = monthly[monthly.index.year < CUTOFF_YEAR]
    return monthly

def load_cboe_ovx():
    """CBOE 原油波动率指数"""
    path = PATHS['cboe_ovx']
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    date_col = 'DATE' if 'DATE' in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    val_col = [c for c in df.columns if c != date_col and pd.api.types.is_numeric_dtype(df[c])]
    if not val_col:
        return None
    df = df[[date_col, val_col[0]]].dropna().rename(columns={val_col[0]: 'ovx'})
    df = df.set_index(date_col).sort_index()
    monthly = df.resample('M').mean()
    monthly = monthly[monthly.index.year < CUTOFF_YEAR]
    return monthly

def load_treasury10y():
    """美国10年期国债收益率"""
    path = PATHS['treasury10y']
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    date_col = 'observation_date' if 'observation_date' in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    val_col = [c for c in df.columns if c != date_col][0]
    df = df[[date_col, val_col]].dropna().rename(columns={val_col: 'treasury10y'})
    df = df.set_index(date_col).sort_index()
    monthly = df.resample('M').last()
    monthly = monthly[monthly.index.year < CUTOFF_YEAR]
    return monthly

def load_fed_funds():
    """美联储政策利率"""
    path = PATHS['fed_funds']
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    date_col = 'observation_date' if 'observation_date' in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    val_col = [c for c in df.columns if c != date_col][0]
    df = df[[date_col, val_col]].dropna().rename(columns={val_col: 'fed_funds'})
    df = df.set_index(date_col).sort_index()
    monthly = df.resample('M').last()
    monthly = monthly[monthly.index.year < CUTOFF_YEAR]
    return monthly

def load_energy_high_yield():
    """能源高收益债收益率"""
    path = PATHS['energy_high_yield']
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    date_col = 'observation_date' if 'observation_date' in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    val_col = [c for c in df.columns if c != date_col][0]
    df = df[[date_col, val_col]].dropna().rename(columns={val_col: 'energy_hy'})
    df = df.set_index(date_col).sort_index()
    monthly = df.resample('M').last()
    monthly = monthly[monthly.index.year < CUTOFF_YEAR]
    return monthly

def load_currency_system():
    """货币体系指标（非美元份额等）"""
    path = PATHS['currency_system']
    if not os.path.exists(path):
        return None
    sep = '\t' if path.endswith('.csv') else ','
    df = pd.read_csv(path, sep=sep, encoding='utf-8')
    date_col = 'Date' if 'Date' in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce', format='%b-%y')
    if df[date_col].isna().all():
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df = df.dropna(subset=[date_col])
    value_cols = [c for c in df.columns if c != date_col and pd.api.types.is_numeric_dtype(df[c])]
    if not value_cols:
        value_cols = [c for c in df.columns if c != date_col][:4]
    df = df[[date_col] + value_cols].set_index(date_col)
    df.columns = [f'currency_{i}' for i in range(len(df.columns))]
    df = df.sort_index()
    df = df[df.index.year < CUTOFF_YEAR]
    return df

def load_africa_energy():
    """非洲能源合作指标（季度）"""
    path = PATHS['africa_energy']
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    date_col = 'Year_Quarter' if 'Year_Quarter' in df.columns else df.columns[0]
    # 如 "2000-Q1" -> 季度末
    q = df[date_col].astype(str).str.replace('"', '')
    try:
        df['_period'] = pd.PeriodIndex(q, freq='Q')
        df['date'] = df['_period'].dt.to_timestamp('Q')
    except Exception:
        return None
    value_col = 'Cooperation_Index' if 'Cooperation_Index' in df.columns else df.select_dtypes(include=[np.number]).columns[0]
    out = df[['date', value_col]].rename(columns={value_col: 'africa_coop'}).set_index('date')
    out = out.sort_index()
    out = out[out.index.year < CUTOFF_YEAR]
    # 季度转月度：前向填充
    monthly = out.resample('M').ffill()
    return monthly

def load_clean_energy_innovation():
    """清洁能源创新指数（年度，多国）——取美国或全球平均"""
    path = PATHS['clean_energy_innovation']
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if 'Year' not in df.columns and 'Country_Code' not in df.columns:
        year_col = df.columns[0]
        df = df.rename(columns={year_col: 'Year'})
    if 'Year' not in df.columns:
        return None
    # 取美国
    if 'Country_Code' in df.columns:
        df_usa = df[df['Country_Code'] == 'USA']
    else:
        df_usa = df
    idx_col = 'Innovation_Index' if 'Innovation_Index' in df_usa.columns else df_usa.select_dtypes(include=[np.number]).columns[0]
    df_usa = df_usa[['Year', idx_col]].dropna()
    df_usa['date'] = pd.to_datetime(df_usa['Year'].astype(str) + '-06-30')
    out = df_usa.set_index('date')[idx_col].rename('clean_energy_idx')
    out = out[out.index.year < CUTOFF_YEAR]
    # 年度转月度：前向填充
    monthly = out.resample('M').ffill()
    return monthly

def load_generic_excel(path, value_col_hint=None, skip_date_like_column=False):
    """通用 Excel 加载：取第一列日期，取一列数值。skip_date_like_column=True 时跳过形如 YYYYMMDD 的数列（避免误用日期列）。"""
    df = safe_read_excel(path)
    if df is None or df.empty:
        return None
    dt = parse_date_col(df)
    if dt is None:
        return None
    nums = df.select_dtypes(include=[np.number])
    if nums.empty:
        return None
    col = value_col_hint if value_col_hint and value_col_hint in nums.columns else None
    if col is None:
        for c in nums.columns:
            s = nums[c].dropna()
            if s.empty or len(s) < 10:
                continue
            # 若数值在 1e7~2.1e7 范围且像 YYYYMMDD，跳过
            if skip_date_like_column and s.median() > 19000000 and s.median() < 21000000:
                continue
            col = c
            break
        if col is None:
            col = nums.columns[0]
    out = pd.DataFrame({'date': pd.to_datetime(dt), 'value': df[col].values}).dropna(subset=['value'])
    out = out.set_index('date').sort_index()
    monthly = out.resample('M').last()
    monthly = monthly[monthly.index.year < CUTOFF_YEAR]
    return monthly

def load_all_and_merge():
    """加载所有可用数据并合并为月度面板（前向填充缺失）"""
    spot = load_spot_price()
    if spot is None or spot.empty:
        raise ValueError("被解释变量（原油现货价格）加载失败，请检查 被解释变量/原油现货价格.xlsx")
    merged = spot.copy()
    merged = merged.rename(columns={'spot_price': 'y'})

    # 期货
    fu = load_futures_price()
    if fu is not None:
        merged = merged.join(fu, how='left')

    # 美元指数
    dx = load_dollar_index()
    if dx is not None:
        merged = merged.join(dx, how='left')

    # CFTC
    cftc = load_cftc()
    if cftc is not None:
        merged = merged.join(cftc, how='left')

    # OVX
    ovx = load_cboe_ovx()
    if ovx is not None:
        merged = merged.join(ovx, how='left')

    # 融资成本
    t10 = load_treasury10y()
    if t10 is not None:
        merged = merged.join(t10, how='left')
    ff = load_fed_funds()
    if ff is not None:
        merged = merged.join(ff, how='left')
    ehy = load_energy_high_yield()
    if ehy is not None:
        merged = merged.join(ehy, how='left')

    # 货币体系（取第一列非美元份额）
    cs = load_currency_system()
    if cs is not None and not cs.empty:
        merged = merged.join(cs['currency_0'].rename('non_usd_share'), how='left')

    # 非洲合作、清洁能源
    afr = load_africa_energy()
    if afr is not None:
        merged = merged.join(afr, how='left')
    ce = load_clean_energy_innovation()
    if ce is not None:
        merged = merged.join(ce, how='left')

    # 供给侧/需求侧/宏观：通用 Excel
    for name, p in [
        ('supply_crude', PATHS['supply']['crude_production']),
        ('supply_shale', PATHS['supply']['shale']),
        ('supply_hydrogen', PATHS['supply']['hydrogen']),
        ('demand_cpi', PATHS['demand']['cpi']),
        ('demand_industrial', PATHS['demand']['industrial_production']),
        ('demand_chicago_fed', PATHS['demand']['chicago_fed']),
        ('demand_real_activity', PATHS['demand']['real_activity']),
        ('macro_gdp', PATHS['macro']['gdp']),
        ('macro_google', PATHS['macro']['google']),
        ('macro_vix', PATHS['macro']['vix']),
        ('supply_gpr', PATHS['supply']['gpr']),
    ]:
        if os.path.exists(p):
            tbl = load_generic_excel(p, skip_date_like_column=(name == 'supply_gpr'))
            if tbl is not None and not tbl.empty:
                merged = merged.join(tbl['value'].rename(name), how='left')

    # 能源公司债利差
    path_ecs = PATHS['energy_company_spread']
    if os.path.exists(path_ecs):
        df = pd.read_csv(path_ecs)
        date_col = [c for c in df.columns if 'date' in c.lower() or 'observation' in c.lower()]
        date_col = date_col[0] if date_col else df.columns[0]
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        val_col = [c for c in df.columns if c != date_col][0]
        df = df[[date_col, val_col]].dropna().rename(columns={val_col: 'energy_spread'}).set_index(date_col)
        df = df.sort_index().resample('M').last()
        df = df[df.index.year < CUTOFF_YEAR]
        merged = merged.join(df, how='left')

    # 时间范围
    merged = merged[merged.index.year >= START_YEAR]
    merged = merged.sort_index()
    # 滞后一期现货价格（提升水平预测）
    if 'y' in merged.columns:
        merged['y_lag1'] = merged['y'].shift(1)
    return merged
