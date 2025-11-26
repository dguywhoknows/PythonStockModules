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

def get_all_stocks() -> list:
    """
    Get comprehensive list of ALL stocks from major US exchanges.
    Includes S&P 500, NASDAQ, and NYSE listings.
    """
    all_stocks = []
    
    # Get S&P 500 stocks
    try:
        print("Fetching S&P 500 stocks...")
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        tables = pd.read_html(url)
        sp500_df = tables[0]
        sp500_stocks = sp500_df['Symbol'].tolist()
        # Handle special cases like BRK.B -> BRK-B for yfinance
        sp500_stocks = [s.replace('.', '-') for s in sp500_stocks]
        all_stocks.extend(sp500_stocks)
        print(f"  Found {len(sp500_stocks)} S&P 500 stocks")
    except Exception as e:
        print(f"  Error fetching S&P 500: {e}")
    
    # Get NASDAQ stocks (top 3000 by market cap)
    try:
        print("Fetching NASDAQ stocks...")
        url = "https://en.wikipedia.org/wiki/NASDAQ-100"
        tables = pd.read_html(url)
        nasdaq_df = tables[0]
        if 'Ticker' in nasdaq_df.columns:
            nasdaq_stocks = nasdaq_df['Ticker'].tolist()
        elif 'Symbol' in nasdaq_df.columns:
            nasdaq_stocks = nasdaq_df['Symbol'].tolist()
        else:
            nasdaq_stocks = []
        nasdaq_stocks = [s.replace('.', '-') for s in nasdaq_stocks]
        all_stocks.extend(nasdaq_stocks)
        print(f"  Found {len(nasdaq_stocks)} NASDAQ-100 stocks")
    except Exception as e:
        print(f"  Error fetching NASDAQ: {e}")
    
    # Get additional stocks from various sources
    # Try to get comprehensive list from stockanalysis.com or similar
    try:
        print("Fetching additional stock listings...")
        # Get stocks from various sectors
        sector_urls = [
            "https://stockanalysis.com/list/sp-500-stocks/",
            "https://stockanalysis.com/list/large-cap-stocks/",
            "https://stockanalysis.com/list/mid-cap-stocks/"
        ]
        for url in sector_urls:
            try:
                resp = requests.get(url, timeout=10)
                if resp.status_code == 200:
                    tables = pd.read_html(resp.text)
                    if tables:
                        df = tables[0]
                        if 'Symbol' in df.columns:
                            symbols = df['Symbol'].astype(str).str.strip().tolist()
                            symbols = [s.replace('.', '-') for s in symbols if s and s.upper() != 'N/A']
                            all_stocks.extend(symbols)
            except:
                continue
    except Exception as e:
        print(f"  Error fetching additional stocks: {e}")
    
    # Remove duplicates while preserving order
    unique = []
    seen = set()
    for stock in all_stocks:
        stock_upper = stock.upper()
        if stock_upper not in seen and stock_upper:
            unique.append(stock)
            seen.add(stock_upper)
    
    print(f"\nTotal unique stocks found: {len(unique)}")
    return unique

def fetch_price_data(tickers: list, start: str = "2020-01-01", end: Optional[str] = None, min_price: float = 5.0) -> pd.DataFrame:
    """
    Fetch price data for multiple tickers with error handling.
    Downloads tickers one at a time to avoid hanging on problematic tickers.
    Filters out stocks with price below min_price.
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
    print(f"Downloading data for {len(tickers)} stocks (filtering price >= ${min_price})...")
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

def get_stock_info(ticker: str) -> Dict[str, Any]:
    """
    Get stock-specific information: market cap, P/E ratio, etc.
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return {
            'ticker': ticker,
            'name': info.get('longName', ticker),
            'market_cap': info.get('marketCap', np.nan),
            'pe_ratio': info.get('trailingPE', np.nan),
            'forward_pe': info.get('forwardPE', np.nan),
            'dividend_yield': info.get('dividendYield', np.nan),
            'beta': info.get('beta', np.nan),
            'sector': info.get('sector', 'Unknown'),
            'industry': info.get('industry', 'Unknown'),
            'current_price': info.get('currentPrice', info.get('regularMarketPrice', np.nan)),
            '52w_high': info.get('fiftyTwoWeekHigh', np.nan),
            '52w_low': info.get('fiftyTwoWeekLow', np.nan)
        }
    except Exception:
        return {
            'ticker': ticker,
            'name': ticker,
            'market_cap': np.nan,
            'pe_ratio': np.nan,
            'forward_pe': np.nan,
            'dividend_yield': np.nan,
            'beta': np.nan,
            'sector': 'Unknown',
            'industry': 'Unknown',
            'current_price': np.nan,
            '52w_high': np.nan,
            '52w_low': np.nan
        }

def analyze_stocks(prices: pd.DataFrame, periods_per_year: int = 252, top_n: int = 20) -> pd.DataFrame:
    """
    Analyze stocks and rank them by performance metrics.
    Returns a DataFrame with the best stocks ranked by composite score.
    """
    returns = pct_returns(prices)
    results = []
    
    print("\nAnalyzing stock performance...")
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
            
            # Get stock info
            stock_info = get_stock_info(ticker)
            
            # Calculate composite score (weighted combination of metrics)
            # Higher Sharpe, higher return, lower volatility, lower drawdown = better
            score = 0.0
            if not np.isnan(sharpe):
                score += sharpe * 0.4  # 40% weight on Sharpe ratio
            if not np.isnan(ann_return):
                score += ann_return * 0.3  # 30% weight on annual return
            if not np.isnan(ann_vol) and ann_vol > 0:
                score -= ann_vol * 0.1  # 10% penalty for volatility
            if not np.isnan(dd):
                score -= abs(dd) * 0.2  # 20% penalty for drawdown
            
            results.append({
                'Ticker': ticker,
                'Name': stock_info['name'],
                'Composite_Score': score,
                'Sharpe_Ratio': sharpe,
                'Sortino_Ratio': sortino,
                'Annual_Return': ann_return,
                'Annual_Volatility': ann_vol,
                'YTD_Return': ytd_return,
                'Max_Drawdown': dd,
                'Market_Cap': stock_info['market_cap'],
                'PE_Ratio': stock_info['pe_ratio'],
                'Dividend_Yield': stock_info['dividend_yield'],
                'Beta': stock_info['beta'],
                'Sector': stock_info['sector'],
                'Industry': stock_info['industry'],
                'Current_Price': stock_info['current_price'],
                '52W_High': stock_info['52w_high'],
                '52W_Low': stock_info['52w_low']
            })
            print("✓")
        except Exception as e:
            print(f"✗ (error: {str(e)[:30]})")
            continue
    
    if not results:
        raise ValueError("No stocks could be analyzed. Check data availability.")
    
    # Create DataFrame and sort by composite score
    df = pd.DataFrame(results)
    df = df.sort_values('Composite_Score', ascending=False, na_last=True)
    
    # Return top N stocks
    return df.head(top_n).reset_index(drop=True)

if __name__ == "__main__":
    print("="*80)
    print("BEST STOCKS TO BUY - PERFORMANCE ANALYSIS")
    print("="*80)
    
    # Get list of ALL stocks
    stocks = get_all_stocks()
    print(f"\nAnalyzing {len(stocks)} stocks...")
    
    # Fetch historical data (3 years) with $5 minimum price filter
    start_date = (datetime.now() - timedelta(days=3*365)).strftime("%Y-%m-%d")
    end_date = datetime.now().strftime("%Y-%m-%d")
    
    prices = fetch_price_data(stocks, start=start_date, end=end_date, min_price=5.0)
    
    # Analyze and rank stocks
    top_stocks = analyze_stocks(prices, top_n=20)
    
    print("\n" + "="*80)
    print("TOP 20 BEST STOCKS TO BUY (Ranked by Composite Score)")
    print("="*80)
    
    # Display summary table
    display_cols = ['Ticker', 'Name', 'Composite_Score', 'Sharpe_Ratio', 'Annual_Return', 
                   'Annual_Volatility', 'YTD_Return', 'Max_Drawdown', 'Sector']
    print(top_stocks[display_cols].to_string(index=False))
    
    print("\n" + "="*80)
    print("DETAILED ANALYSIS OF TOP 10 STOCKS")
    print("="*80)
    
    for idx, row in top_stocks.head(10).iterrows():
        print(f"\n{idx+1}. {row['Ticker']} - {row['Name']}")
        print(f"   Composite Score: {row['Composite_Score']:.4f}")
        print(f"   Sharpe Ratio: {row['Sharpe_Ratio']:.3f}")
        if not np.isnan(row['Sortino_Ratio']):
            print(f"   Sortino Ratio: {row['Sortino_Ratio']:.3f}")
        print(f"   Annual Return: {row['Annual_Return']*100:.2f}%")
        print(f"   Annual Volatility: {row['Annual_Volatility']*100:.2f}%")
        if not np.isnan(row['YTD_Return']):
            print(f"   YTD Return: {row['YTD_Return']*100:.2f}%")
        print(f"   Max Drawdown: {row['Max_Drawdown']*100:.2f}%")
        print(f"   Sector: {row['Sector']}")
        print(f"   Industry: {row['Industry']}")
        if not np.isnan(row['Current_Price']):
            print(f"   Current Price: ${row['Current_Price']:.2f}")
        if not np.isnan(row['Market_Cap']):
            print(f"   Market Cap: ${row['Market_Cap']/1e9:.2f}B")
        if not np.isnan(row['PE_Ratio']):
            print(f"   P/E Ratio: {row['PE_Ratio']:.2f}")
        if not np.isnan(row['Dividend_Yield']):
            print(f"   Dividend Yield: {row['Dividend_Yield']*100:.2f}%")
        if not np.isnan(row['Beta']):
            print(f"   Beta: {row['Beta']:.2f}")
    
    print("\n" + "="*80)
    print("RECOMMENDED STOCKS (Top 10 Tickers)")
    print("="*80)
    top_10_tickers = top_stocks.head(10)['Ticker'].tolist()
    print(",".join(top_10_tickers))

