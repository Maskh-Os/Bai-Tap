import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from vnstock import stock_historical_data
from typing import List, Dict, Tuple, Optional
import warnings

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="talk", palette="viridis")

MSSV_CHAN = True
START_DATE = '2020-01-01'
END_DATE = datetime.now().strftime('%Y-%m-%d')

def get_tickers(is_vn30: bool) -> Tuple[List[str], str]:
    if is_vn30:
        # Đã đổi từ 'E1VFVN30' sang 'VNINDEX' theo yêu cầu
        return ['ACB', 'BCM', 'BID', 'BVH', 'CTG', 'FPT', 'GAS', 'GVR', 'HDB', 'HPG', 
                'MBB', 'MSN', 'MWG', 'PLX', 'POW', 'SAB', 'SHB', 'SSB', 'SSI', 'STB', 
                'TCB', 'TPB', 'VCB', 'VHM', 'VIB', 'VIC', 'VJC', 'VNM', 'VPB', 'VRE'], 'VNINDEX'
    return ['BVS', 'CAP', 'CEO', 'CMS', 'DTD', 'HUT', 'IDC', 'L14', 'LAS', 'MBS', 
            'NBC', 'NTP', 'PVS', 'PVC', 'SHS', 'SLS', 'TNG', 'TVC', 'VC3', 'VCS', 'VGS'], 'HNXINDEX'

def fetch_single_stock(symbol: str) -> pd.Series:
    try:
        df = stock_historical_data(symbol=symbol, start_date=START_DATE, end_date=END_DATE, resolution='1D', type='stock')
        if df is None or df.empty:
            return pd.Series(dtype=float)
        
        df.columns = df.columns.str.lower()
        time_col = 'time' if 'time' in df.columns else 'tradingdate'
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.set_index(time_col)
        df = df[~df.index.duplicated(keep='last')]
        return df['close']
    except:
        return pd.Series(dtype=float)

def fetch_market_data(tickers: List[str], market_idx: str) -> pd.DataFrame:
    print(f"⚡ Processing data pipeline for {len(tickers)} tickers...")
    
    data_pool = {}
    with ThreadPoolExecutor(max_workers=10) as executor:
        future_to_stock = {executor.submit(fetch_single_stock, t): t for t in tickers}
        future_to_stock[executor.submit(fetch_single_stock, market_idx)] = 'MARKET'
        
        for future in as_completed(future_to_stock):
            stock = future_to_stock[future]
            try:
                data = future.result()
                if not data.empty:
                    data_pool[stock] = data
            except:
                continue

    df = pd.DataFrame(data_pool)
    if 'MARKET' not in df.columns:
        df['MARKET'] = df.mean(axis=1)
    
    return df.dropna(how='all').fillna(method='ffill').dropna()

def calculate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df_monthly = df.resample('ME').last()
    returns = np.log(df_monthly / df_monthly.shift(1)).dropna()
    return returns

def run_arima_forecast(series: pd.Series, stock_name: str) -> None:
    print(f"\n🚀 Running ARIMA Analytics for {stock_name}")
    try:
        model = ARIMA(series, order=(1, 0, 1)).fit()
    except:
        model = ARIMA(series, order=(1, 0, 0)).fit()
        
    forecast = model.get_forecast(steps=1)
    pred_val = forecast.predicted_mean.iloc[0]
    conf_int = forecast.conf_int().iloc[0]

    print(f"► Next Month Prediction: {pred_val:.4%}")
    print(f"► Confidence Interval: [{conf_int.iloc[0]:.4f}, {conf_int.iloc[1]:.4f}]")

    plt.figure(figsize=(12, 6))
    plt.plot(series.index[-24:], series[-24:], label='Historical', linewidth=2.5, color='#2c3e50')
    plt.scatter(forecast.predicted_mean.index, forecast.predicted_mean, 
                color='#e74c3c', s=100, zorder=5, label='Forecast', edgecolors='white')
    plt.fill_between(forecast.predicted_mean.index, conf_int.iloc[0], conf_int.iloc[1], color='#e74c3c', alpha=0.2)
    plt.title(f"ARIMA Projection: {stock_name}", fontsize=16, fontweight='bold')
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.show()

def analyze_portfolio(returns: pd.DataFrame) -> pd.DataFrame:
    print("\n⚖️  Calculating CAPM Beta Coefficients...")
    market_ret = returns['MARKET']
    results = []

    for col in returns.columns:
        if col == 'MARKET': continue
        beta, alpha, _, _, _ = stats.linregress(market_ret, returns[col])
        results.append({'Ticker': col, 'Beta': beta, 'Alpha': alpha})

    return pd.DataFrame(results).sort_values('Beta', ascending=False).set_index('Ticker')

def visualize_beta(df_capm: pd.DataFrame) -> None:
    plt.figure(figsize=(14, 7))
    colors = ['#e74c3c' if x > 1 else '#2ecc71' for x in df_capm['Beta']]
    sns.barplot(x=df_capm.index, y=df_capm['Beta'], palette=colors)
    plt.axhline(1, color='#34495e', linestyle='--', linewidth=2, alpha=0.8)
    plt.text(len(df_capm)-1, 1.05, 'Market Benchmark (β=1)', color='#34495e', fontweight='bold')
    plt.title('Systematic Risk Analysis (Beta)', fontsize=18, pad=20)
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()

def main():
    tickers, market_idx = get_tickers(MSSV_CHAN)
    raw_data = fetch_market_data(tickers, market_idx)
    
    if raw_data.empty:
        print("❌ Critical Error: Data pipeline failed.")
        return

    log_returns = calculate_metrics(raw_data)
    print(f"✓ Data loaded: {log_returns.shape[0]} months, {log_returns.shape[1]} assets")

    target_stock = 'FPT' if 'FPT' in log_returns.columns else log_returns.columns[0]
    run_arima_forecast(log_returns[target_stock], target_stock)

    capm_df = analyze_portfolio(log_returns)
    
    print("\n🔥 HIGH BETA (Aggressive Strategy):")
    print(capm_df.head(5).index.tolist())
    
    print("\n🛡️  LOW BETA (Defensive Strategy):")
    print(capm_df[capm_df['Beta'] > 0].tail(5).index.tolist())

    visualize_beta(capm_df)

if __name__ == "__main__":
    main()