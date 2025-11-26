import math
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any
import yfinance as yf
from datetime import datetime, timedelta
import time
import requests

def pct_returns(prices: pd.DataFrame) -> pd.DataFrame:
    r = prices.pct_change()
    return r.dropna()

def annualize_return(ret: pd.Series, periods_per_year: int = 252) -> float:
    compounded = (1 + ret).prod()
    n = ret.shape[0]
    if n == 0:
        return float("nan")
    return compounded ** (periods_per_year / n) - 1

def annualize_vol(ret: pd.Series, periods_per_year: int = 252) -> float:
    return float(ret.std(ddof=1) * math.sqrt(periods_per_year))

def sharpe_ratio(ret: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> float:
    rf_period = (1 + rf) ** (1 / periods_per_year) - 1 if rf else 0.0
    excess = ret - rf_period
    ann_excess = annualize_return(excess, periods_per_year)
    ann_vol = annualize_vol(ret, periods_per_year)
    if ann_vol == 0:
        return float("nan")
    return float(ann_excess / ann_vol)

def sortino_ratio(ret: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> float:
    rf_period = (1 + rf) ** (1 / periods_per_year) - 1 if rf else 0.0
    excess = ret - rf_period
    negative = ret[ret < rf_period]
    if negative.size == 0:
        return float("nan")
    downside = negative.std(ddof=1) * math.sqrt(periods_per_year)
    ann_excess = annualize_return(excess, periods_per_year)
    if downside == 0:
        return float("nan")
    return float(ann_excess / downside)

def max_drawdown(prices: pd.Series) -> Tuple[float, Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    running_max = prices.cummax()
    drawdown = (prices - running_max) / running_max
    if drawdown.empty:
        return 0.0, None, None
    idxmin = drawdown.idxmin()
    idxmax = prices[:idxmin].idxmax() if idxmin is not None and not prices[:idxmin].empty else None
    return float(drawdown.min()), idxmax, idxmin

def get_all_etfs() -> list:
    """
    Get comprehensive list of ALL ETFs from various sources.
    """
    all_etfs = []
    
    # Get ETFs from Wikipedia
    try:
        print("Fetching ETFs from Wikipedia...")
        url = "https://en.wikipedia.org/wiki/List_of_American_exchange-traded_funds"
        tables = pd.read_html(url)
        for table in tables:
            if 'Symbol' in table.columns or 'Ticker' in table.columns:
                col = 'Symbol' if 'Symbol' in table.columns else 'Ticker'
                etfs = table[col].astype(str).str.strip().tolist()
                etfs = [e.replace('.', '-') for e in etfs if e and e.upper() != 'N/A']
                all_etfs.extend(etfs)
        print(f"  Found {len(set(all_etfs))} unique ETFs from Wikipedia")
    except Exception as e:
        print(f"  Error fetching from Wikipedia: {e}")
    
    # Get ETFs from stockanalysis.com
    try:
        print("Fetching ETFs from stockanalysis.com...")
        etf_urls = [
            "https://stockanalysis.com/list/etfs/",
            "https://stockanalysis.com/list/sector-etfs/",
            "https://stockanalysis.com/list/international-etfs/",
            "https://stockanalysis.com/list/bond-etfs/",
            "https://stockanalysis.com/list/commodity-etfs/"
        ]
        for url in etf_urls:
            try:
                resp = requests.get(url, timeout=10)
                if resp.status_code == 200:
                    tables = pd.read_html(resp.text)
                    for table in tables:
                        if 'Symbol' in table.columns or 'Ticker' in table.columns:
                            col = 'Symbol' if 'Symbol' in table.columns else 'Ticker'
                            symbols = table[col].astype(str).str.strip().tolist()
                            symbols = [s.replace('.', '-') for s in symbols if s and s.upper() != 'N/A']
                            all_etfs.extend(symbols)
            except:
                continue
    except Exception as e:
        print(f"  Error fetching from stockanalysis.com: {e}")
    
    # Add comprehensive known ETF list as fallback
    known_etfs = [
        "SPY", "IVV", "VOO", "VTI", "ITOT", "QQQ", "DIA", "MDY", "IWM", "IJH", "VO",
        "IJR", "VB", "VUG", "IVW", "SPYG", "IWF", "SCHG", "VTV", "IVE", "SPYV", "IWD",
        "SCHV", "XLK", "VGT", "FTEC", "IGV", "SOXX", "SMH", "XLV", "VHT", "FHLC", "IBB",
        "XBI", "XLF", "VFH", "FNCL", "KRE", "KBWB", "XLY", "VCR", "FDIS", "XLP", "VDC",
        "FSTA", "XLE", "VDE", "FENY", "USO", "UNG", "XLI", "VIS", "FIDU", "XLB", "VAW",
        "FMAT", "XLU", "VPU", "FUTY", "XLRE", "VNQ", "SCHH", "IYR", "VNQI", "XLC", "VOX",
        "FCOM", "EFA", "VEA", "IXUS", "VXUS", "IEFA", "SCHF", "EEM", "VWO", "IEMG", "SCHE",
        "FEM", "FXI", "MCHI", "ASHR", "KWEB", "VGK", "IEV", "FEZ", "EZU", "EWJ", "DXJ",
        "FJPN", "AGG", "BND", "TLT", "LQD", "HYG", "SHY", "IEF", "GLD", "SLV", "DBA", "DBC",
        "PDBC", "BITO", "ETHE", "GBTC", "VYM", "DVY", "SCHD", "HDV", "SPHD", "ESG", "ESGU",
        "ESGD", "ESGE", "SUSL", "DSI", "ESGV", "ICLN", "QCLN", "PBW", "TAN", "FAN", "PBD",
        "ACES", "ARKK", "ARKQ", "ARKG", "ARKF", "ARKW", "SPDW", "SPEM", "SPTM", "SPTS",
        "VIG", "VIGI", "VYMI", "VSS", "EWZ", "EWY", "EWH", "EWA", "EWC"
    ]
    all_etfs.extend(known_etfs)
    
    # Remove duplicates while preserving order
    unique = []
    seen = set()
    for etf in all_etfs:
        etf_upper = etf.upper()
        if etf_upper not in seen and etf_upper:
            unique.append(etf)
            seen.add(etf_upper)
    
    print(f"\nTotal unique ETFs found: {len(unique)}")
    return unique

def fetch_price_data(tickers: list, start: str = "2020-01-01", end: Optional[str] = None, min_price: float = 5.0) -> pd.DataFrame:
    """
    Fetch price data for multiple tickers with error handling.
    Downloads tickers one at a time to avoid hanging on problematic tickers.
    Filters out ETFs with price below min_price.
    """
    results = {}
    failed_tickers = []
    filtered_out = []
    
    def download_single_ticker(ticker):
        """Download a single ticker with timeout protection"""
        try:
            ticker_obj = yf.Ticker(ticker)
            # First check current price to filter
            info = ticker_obj.info
            current_price = info.get('currentPrice') or info.get('regularMarketPrice') or info.get('previousClose')
            
            # Filter by price
            if current_price is None or current_price < min_price:
                return None, ticker, 'price_filter'
            
            hist = ticker_obj.history(start=start, end=end, auto_adjust=True, timeout=10)
            if hist.empty:
                return None, ticker, 'no_data'
            # Get Close or Adj Close
            if 'Close' in hist.columns:
                return hist['Close'], ticker, None
            elif 'Adj Close' in hist.columns:
                return hist['Adj Close'], ticker, None
            else:
                return None, ticker, 'no_data'
        except Exception as e:
            return None, ticker, 'error'
    
    # Download tickers one at a time to avoid hanging
    print(f"Downloading data for {len(tickers)} ETFs (filtering price >= ${min_price})...")
    for i, ticker in enumerate(tickers, 1):
        if i % 100 == 0:
            print(f"  Progress: {i}/{len(tickers)} (Found {len(results)} valid, {len(filtered_out)} filtered)")
        print(f"  [{i}/{len(tickers)}] Fetching {ticker}...", end=" ", flush=True)
        try:
            price_data, ticker_name, reason = download_single_ticker(ticker)
            if price_data is not None and not price_data.empty:
                results[ticker_name] = price_data
                print("✓")
            else:
                if reason == 'price_filter':
                    filtered_out.append(ticker_name)
                    print(f"✗ (price < ${min_price})")
                else:
                    failed_tickers.append(ticker_name)
                    print("✗ (no data)")
        except KeyboardInterrupt:
            print("\nDownload interrupted by user.")
            break
        except Exception as e:
            failed_tickers.append(ticker)
            print(f"✗ (error: {str(e)[:50]})")
        # Small delay to avoid rate limiting
        time.sleep(0.05)
    
    if not results:
        raise ValueError("Failed to download data for any tickers. Check ticker symbols and network connection.")
    
    print(f"\nSummary:")
    print(f"  Successfully downloaded: {len(results)} ticker(s)")
    print(f"  Filtered out (price < ${min_price}): {len(filtered_out)} ticker(s)")
    print(f"  Failed downloads: {len(failed_tickers)} ticker(s)")
    
    # Combine all successful downloads into a single DataFrame
    combined = pd.DataFrame(results)
    return combined

def get_etf_info(ticker: str) -> Dict[str, Any]:
    """
    Get ETF-specific information: expense ratio, AUM, etc.
    """
    try:
        etf = yf.Ticker(ticker)
        info = etf.info
        return {
            'ticker': ticker,
            'name': info.get('longName', ticker),
            'expense_ratio': info.get('annualReportExpenseRatio', info.get('expenseRatio', np.nan)),
            'aum': info.get('totalAssets', np.nan),
            'ytd_return': info.get('ytdReturn', np.nan),
            'beta': info.get('beta', np.nan),
            'dividend_yield': info.get('dividendYield', np.nan),
            'category': info.get('category', 'Unknown'),
            'sector': info.get('sector', 'Unknown'),
            'current_price': info.get('currentPrice', info.get('regularMarketPrice', np.nan)),
            '52w_high': info.get('fiftyTwoWeekHigh', np.nan),
            '52w_low': info.get('fiftyTwoWeekLow', np.nan)
        }
    except Exception:
        return {
            'ticker': ticker,
            'name': ticker,
            'expense_ratio': np.nan,
            'aum': np.nan,
            'ytd_return': np.nan,
            'beta': np.nan,
            'dividend_yield': np.nan,
            'category': 'Unknown',
            'sector': 'Unknown',
            'current_price': np.nan,
            '52w_high': np.nan,
            '52w_low': np.nan
        }

def analyze_etfs(prices: pd.DataFrame, periods_per_year: int = 252, top_n: int = 20) -> pd.DataFrame:
    """
    Analyze ETFs and rank them by performance metrics.
    Returns a DataFrame with the best ETFs ranked by composite score.
    """
    returns = pct_returns(prices)
    results = []
    
    print("\nAnalyzing ETF performance...")
    for i, ticker in enumerate(prices.columns, 1):
        print(f"  [{i}/{len(prices.columns)}] Analyzing {ticker}...", end=" ", flush=True)
        try:
            ticker_returns = returns[ticker].dropna()
            if ticker_returns.empty:
                print("✗ (no returns)")
                continue
            
            ticker_prices = prices[ticker].dropna()
            if ticker_prices.empty:
                print("✗ (no prices)")
                continue
            
            # Calculate performance metrics
            ann_return = annualize_return(ticker_returns, periods_per_year)
            ann_vol = annualize_vol(ticker_returns, periods_per_year)
            sharpe = sharpe_ratio(ticker_returns, periods_per_year=periods_per_year)
            sortino = sortino_ratio(ticker_returns, periods_per_year=periods_per_year)
            dd, peak_date, trough_date = max_drawdown(ticker_prices)
            
            # Calculate YTD return
            current_year = datetime.now().year
            ytd_start = f"{current_year}-01-01"
            try:
                ytd_prices = ticker_prices[ticker_prices.index >= ytd_start]
                if len(ytd_prices) > 1:
                    ytd_return = (ytd_prices.iloc[-1] / ytd_prices.iloc[0]) - 1
                else:
                    ytd_return = np.nan
            except:
                ytd_return = np.nan
            
            # Get ETF info
            etf_info = get_etf_info(ticker)
            
            # Calculate composite score (weighted combination of metrics)
            # Higher Sharpe, higher return, lower volatility, lower drawdown, lower expense ratio = better
            score = 0.0
            if not np.isnan(sharpe):
                score += sharpe * 0.35  # 35% weight on Sharpe ratio
            if not np.isnan(ann_return):
                score += ann_return * 0.30  # 30% weight on annual return
            if not np.isnan(ann_vol) and ann_vol > 0:
                score -= ann_vol * 0.10  # 10% penalty for volatility
            if not np.isnan(dd):
                score -= abs(dd) * 0.15  # 15% penalty for drawdown
            if not np.isnan(etf_info['expense_ratio']):
                score -= etf_info['expense_ratio'] * 10  # Penalty for expense ratio (scaled)
            
            results.append({
                'Ticker': ticker,
                'ETF_Name': etf_info['name'],
                'Composite_Score': score,
                'Sharpe_Ratio': sharpe,
                'Sortino_Ratio': sortino,
                'Annual_Return': ann_return,
                'Annual_Volatility': ann_vol,
                'YTD_Return': ytd_return,
                'Max_Drawdown': dd,
                'Expense_Ratio': etf_info['expense_ratio'],
                'AUM': etf_info['aum'],
                'Dividend_Yield': etf_info['dividend_yield'],
                'Beta': etf_info['beta'],
                'Category': etf_info['category'],
                'Sector': etf_info['sector'],
                'Current_Price': etf_info['current_price'],
                '52W_High': etf_info['52w_high'],
                '52W_Low': etf_info['52w_low']
            })
            print("✓")
        except Exception as e:
            print(f"✗ (error: {str(e)[:30]})")
            continue
    
    if not results:
        raise ValueError("No ETFs could be analyzed. Check data availability.")
    
    # Create DataFrame and sort by composite score
    df = pd.DataFrame(results)
    df = df.sort_values('Composite_Score', ascending=False, na_last=True)
    
    # Return top N ETFs
    return df.head(top_n).reset_index(drop=True)

if __name__ == "__main__":
    print("="*80)
    print("BEST ETFs TO BUY - PERFORMANCE ANALYSIS")
    print("="*80)
    
    # Get list of ALL ETFs
    etfs = get_all_etfs()
    print(f"\nAnalyzing {len(etfs)} ETFs...")
    
    # Fetch historical data (3 years) with $5 minimum price filter
    start_date = (datetime.now() - timedelta(days=3*365)).strftime("%Y-%m-%d")
    end_date = datetime.now().strftime("%Y-%m-%d")
    
    prices = fetch_price_data(etfs, start=start_date, end=end_date, min_price=5.0)
    
    # Analyze and rank ETFs
    top_etfs = analyze_etfs(prices, top_n=20)
    
    print("\n" + "="*80)
    print("TOP 20 BEST ETFs TO BUY (Ranked by Composite Score)")
    print("="*80)
    
    # Display summary table
    display_cols = ['Ticker', 'ETF_Name', 'Composite_Score', 'Sharpe_Ratio', 'Annual_Return', 
                   'Annual_Volatility', 'YTD_Return', 'Max_Drawdown', 'Expense_Ratio', 'Category']
    print(top_etfs[display_cols].to_string(index=False))
    
    print("\n" + "="*80)
    print("DETAILED ANALYSIS OF TOP 10 ETFs")
    print("="*80)
    
    for idx, row in top_etfs.head(10).iterrows():
        print(f"\n{idx+1}. {row['Ticker']} - {row['ETF_Name']}")
        print(f"   Composite Score: {row['Composite_Score']:.4f}")
        print(f"   Sharpe Ratio: {row['Sharpe_Ratio']:.3f}")
        if not np.isnan(row['Sortino_Ratio']):
            print(f"   Sortino Ratio: {row['Sortino_Ratio']:.3f}")
        print(f"   Annual Return: {row['Annual_Return']*100:.2f}%")
        print(f"   Annual Volatility: {row['Annual_Volatility']*100:.2f}%")
        if not np.isnan(row['YTD_Return']):
            print(f"   YTD Return: {row['YTD_Return']*100:.2f}%")
        print(f"   Max Drawdown: {row['Max_Drawdown']*100:.2f}%")
        if not np.isnan(row['Expense_Ratio']):
            print(f"   Expense Ratio: {row['Expense_Ratio']*100:.2f}%")
        if not np.isnan(row['AUM']):
            print(f"   Assets Under Management: ${row['AUM']/1e9:.2f}B")
        print(f"   Category: {row['Category']}")
        if not np.isnan(row['Dividend_Yield']):
            print(f"   Dividend Yield: {row['Dividend_Yield']*100:.2f}%")
        if not np.isnan(row['Beta']):
            print(f"   Beta: {row['Beta']:.2f}")
        if not np.isnan(row['Current_Price']):
            print(f"   Current Price: ${row['Current_Price']:.2f}")
    
    print("\n" + "="*80)
    print("RECOMMENDED ETFs (Top 10 Tickers)")
    print("="*80)
    top_10_tickers = top_etfs.head(10)['Ticker'].tolist()
    print(",".join(top_10_tickers))
