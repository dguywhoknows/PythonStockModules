import math
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any
from scipy.optimize import minimize
# Lazy import for scipy.stats to avoid hanging on import
_norm = None
_sm = None
_HAS_STATSMODELS = False

def _get_norm():
    global _norm
    if _norm is None:
        from scipy.stats import norm
        _norm = norm
    return _norm

def _get_statsmodels():
    global _sm, _HAS_STATSMODELS
    if _sm is not None:
        return _sm
    try:
        import statsmodels.api as sm  # type: ignore
        _sm = sm
        _HAS_STATSMODELS = True
    except Exception:
        _sm = None
        _HAS_STATSMODELS = False
    return _sm
import requests
import yfinance as yf

def pct_returns(prices: pd.DataFrame) -> pd.DataFrame:
    r = prices.pct_change()
    return r.dropna()

def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    r = np.log(prices / prices.shift(1))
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

def historical_var(ret: pd.Series, level: float = 0.05) -> float:
    arr = ret.dropna().values
    if arr.size == 0:
        return float("nan")
    return float(-np.percentile(arr, level * 100))

def parametric_var(ret: pd.Series, level: float = 0.05) -> float:
    r = ret.dropna()
    if r.empty:
        return float("nan")
    mu = float(r.mean())
    sigma = float(r.std(ddof=1))
    norm = _get_norm()
    z = norm.ppf(level)
    return float(-(mu + z * sigma))

def portfolio_return(weights: np.ndarray, mean_returns: np.ndarray) -> float:
    return float(np.dot(weights, mean_returns))

def portfolio_volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    return float(math.sqrt(float(weights.T @ cov @ weights)))

def enforce_bounds(weights: np.ndarray, bounds: Tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
    low, high = bounds
    w = np.clip(weights, low, high)
    s = w.sum()
    if s > 0:
        return w / s
    return w

def mean_variance_optimizer(
    mean_returns: np.ndarray,
    cov: np.ndarray,
    target_return: Optional[float] = None,
    allow_short: bool = False,
    weight_bounds: Tuple[float, float] = (0.0, 1.0),
) -> Dict[str, Any]:
    n = len(mean_returns)
    x0 = np.repeat(1.0 / n, n)
    if allow_short:
        bounds = tuple((None, None) for _ in range(n))
    else:
        bounds = tuple((weight_bounds[0], weight_bounds[1]) for _ in range(n))
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if target_return is not None:
        cons.append({"type": "eq", "fun": lambda w: float(np.dot(w, mean_returns) - target_return)})
    def fun(w):
        return float(w.T @ cov @ w)
    res = minimize(fun, x0, method="SLSQP", bounds=bounds, constraints=cons)
    if not res.success:
        raise RuntimeError("Optimization failed: " + str(res.message))
    w = res.x
    w = enforce_bounds(w, weight_bounds)
    return {"weights": w, "ret": portfolio_return(w, mean_returns), "vol": portfolio_volatility(w, cov)}

class SimpleBacktest:
    def __init__(self, prices: pd.DataFrame, signals: pd.DataFrame, initial_capital: float = 1_000_000.0,
                 rebal_freq: str = 'D', transaction_cost: float = 0.0):
        self.prices = prices.copy().sort_index()
        self.returns = pct_returns(self.prices)
        self.signals = signals.reindex_like(self.prices).ffill().fillna(0.0)
        self.capital = initial_capital
        self.rebal_freq = rebal_freq
        self.transaction_cost = transaction_cost

    def run(self) -> pd.Series:
        dates = self.prices.index.intersection(self.signals.index)
        weights = self.signals.loc[dates]
        denom = weights.abs().sum(axis=1).replace(0, 1)
        weights = weights.div(denom, axis=0)
        shifted = weights.shift(1).fillna(0.0)
        daily_ret = (shifted * self.returns.loc[dates]).sum(axis=1)
        turnover = (weights - shifted).abs().sum(axis=1).fillna(0)
        cost = turnover * self.transaction_cost
        net_daily = daily_ret - cost
        eq = (1 + net_daily).cumprod() * self.capital
        return eq

    def performance_summary(self, eq: pd.Series, periods_per_year: int = 252) -> Dict[str, Any]:
        r = pct_returns(eq)
        ann_ret = annualize_return(r, periods_per_year)
        ann_vol = annualize_vol(r, periods_per_year)
        dd, peak, trough = max_drawdown(eq)
        sr = sharpe_ratio(r, periods_per_year=periods_per_year)
        return {"equity_final": float(eq.iloc[-1]) if not eq.empty else 0.0, "ann_return": ann_ret, "ann_vol": ann_vol,
                "max_drawdown": float(dd), "sharpe": sr, "peak": peak, "trough": trough}

def capm_regression(asset_returns: pd.Series, market_returns: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> Dict[str, Any]:
    sm_mod = _get_statsmodels()
    if sm_mod is None:
        raise RuntimeError("statsmodels is required for regression functions. Install statsmodels.")
    df = pd.concat([asset_returns, market_returns], axis=1).dropna()
    df.columns = ['asset', 'market']
    rf_period = (1 + rf) ** (1 / periods_per_year) - 1 if rf else 0.0
    y = df['asset'] - rf_period
    x = df['market'] - rf_period
    x = sm_mod.add_constant(x)
    model = sm_mod.OLS(y, x).fit()
    alpha_period = float(model.params['const'])
    beta = float(model.params['market'])
    alpha_ann = (1 + alpha_period) ** periods_per_year - 1 if alpha_period > -1 else alpha_period * periods_per_year
    return {
        "alpha_period": alpha_period,
        "alpha_annual": float(alpha_ann),
        "beta": beta,
        "t_stats": model.tvalues.to_dict(),
        "pvalues": model.pvalues.to_dict(),
        "rsquared": float(model.rsquared),
        "summary": model.summary().as_text()
    }

def sample_cov_matrix(returns: pd.DataFrame) -> np.ndarray:
    return np.asarray(returns.cov(ddof=1))

def sample_mean_returns(returns: pd.DataFrame) -> np.ndarray:
    return returns.mean().values

def _get_ticker_info_safe(ticker: str, timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    """
    Safely get ticker info with timeout protection to prevent hanging.
    Returns None if timeout or error occurs.
    """
    import threading
    result = [None]
    exception = [None]
    
    def fetch_info():
        try:
            etf = yf.Ticker(ticker)
            result[0] = etf.info
        except Exception as e:
            exception[0] = e
    
    thread = threading.Thread(target=fetch_info)
    thread.daemon = True
    thread.start()
    thread.join(timeout=timeout)
    
    if thread.is_alive():
        # Thread is still running, timeout occurred
        return None
    
    if exception[0]:
        return None
    
    return result[0]

def check_theme_alignment(ticker: str) -> Dict[str, bool]:
    """
    Check if an ETF is aligned with urban development or community support themes.
    Returns dict with 'urban_development' and 'community_support' boolean flags.
    """
    urban_keywords = ['urban', 'city', 'infrastructure', 'development', 'housing', 'real estate', 
                     'construction', 'smart city', 'municipal', 'transit', 'transportation']
    community_keywords = ['community', 'social', 'charity', 'nonprofit', 'foundation', 'outreach',
                         'support', 'welfare', 'housing', 'affordable', 'access', 'inclusion']
    
    info = _get_ticker_info_safe(ticker)
    if info is None:
        return {'urban_development': False, 'community_support': False}
    
    try:
        # Get text fields to search
        text_fields = []
        for field in ['longBusinessSummary', 'longName', 'sector', 'industry', 'description']:
            if field in info and info[field]:
                text_fields.append(str(info[field]).lower())
        
        combined_text = ' '.join(text_fields)
        
        urban_match = any(keyword in combined_text for keyword in urban_keywords)
        community_match = any(keyword in combined_text for keyword in community_keywords)
        
        return {'urban_development': urban_match, 'community_support': community_match}
    except Exception:
        # If we can't process info, assume no match
        return {'urban_development': False, 'community_support': False}

def check_location(ticker: str) -> Dict[str, bool]:
    """
    Check if an ETF or its holdings are based in Detroit or Philadelphia.
    Returns dict with 'detroit' and 'philadelphia' boolean flags.
    """
    detroit_keywords = ['detroit', 'mi', 'michigan']
    philadelphia_keywords = ['philadelphia', 'philly', 'pa', 'pennsylvania']
    
    info = _get_ticker_info_safe(ticker)
    if info is None:
        return {'detroit': False, 'philadelphia': False}
    
    try:
        # Get location fields to search
        location_fields = []
        for field in ['city', 'state', 'address1', 'address2', 'address3', 'fullTimeEmployees', 
                     'longBusinessSummary', 'longName', 'headquarters']:
            if field in info and info[field]:
                location_fields.append(str(info[field]).lower())
        
        combined_text = ' '.join(location_fields)
        
        detroit_match = any(keyword in combined_text for keyword in detroit_keywords)
        philadelphia_match = any(keyword in combined_text for keyword in philadelphia_keywords)
        
        return {'detroit': detroit_match, 'philadelphia': philadelphia_match}
    except Exception:
        # If we can't process info, assume no match
        return {'detroit': False, 'philadelphia': False}

def check_international(ticker: str) -> Dict[str, Optional[str]]:
    """
    Check if an ETF is international (not US-based) and get country/exchange info.
    Returns dict with 'is_international' boolean and 'country', 'exchange' strings.
    """
    # US exchanges
    us_exchanges = ['nasdaq', 'nyse', 'amex', 'otc', 'nasdaq gs', 'nasdaq cm', 'nyse arca']
    
    info = _get_ticker_info_safe(ticker)
    if info is None:
        # If we can't fetch info, check suffix only
        international_suffixes = ['.TO', '.L', '.T', '.HK', '.SS', '.SZ', '.PA', '.DE', '.AS', '.BR']
        has_suffix = any(ticker.endswith(suffix) for suffix in international_suffixes)
        if has_suffix:
            suffix_map = {
                '.TO': ('TSX', 'Canada'), '.L': ('LSE', 'UK'), '.T': ('TSE', 'Japan'),
                '.HK': ('HKEX', 'Hong Kong'), '.SS': ('SSE', 'China'), '.SZ': ('SZSE', 'China'),
                '.PA': ('Euronext Paris', 'France'), '.DE': ('XETR', 'Germany'),
                '.AS': ('Euronext Amsterdam', 'Netherlands'), '.BR': ('B3', 'Brazil')
            }
            for suffix, (ex, cntry) in suffix_map.items():
                if ticker.endswith(suffix):
                    return {'is_international': True, 'country': cntry, 'exchange': ex}
        return {'is_international': False, 'country': None, 'exchange': None}
    
    try:
        # Check exchange
        exchange = info.get('exchange', '').lower() if info.get('exchange') else ''
        country = info.get('country', '') if info.get('country') else ''
        
        # Check if ticker has international suffix (e.g., .TO, .L, .T, .HK)
        international_suffixes = ['.TO', '.L', '.T', '.HK', '.SS', '.SZ', '.PA', '.DE', '.AS', '.BR']
        has_suffix = any(ticker.endswith(suffix) for suffix in international_suffixes)
        
        # Determine if international
        is_international = False
        if has_suffix:
            is_international = True
        elif exchange and not any(us_ex in exchange for us_ex in us_exchanges):
            is_international = True
        elif country and country.lower() not in ['united states', 'usa', 'us', '']:
            is_international = True
        
        # Get exchange name
        exchange_name = info.get('exchange', 'Unknown')
        if has_suffix:
            # Map suffixes to exchange names
            suffix_map = {
                '.TO': 'TSX', '.L': 'LSE', '.T': 'TSE', '.HK': 'HKEX',
                '.SS': 'SSE', '.SZ': 'SZSE', '.PA': 'Euronext Paris', '.DE': 'XETR',
                '.AS': 'Euronext Amsterdam', '.BR': 'B3'
            }
            for suffix, ex_name in suffix_map.items():
                if ticker.endswith(suffix):
                    exchange_name = ex_name
                    break
        
        # Get country name
        country_name = country if country else 'Unknown'
        if has_suffix:
            # Map suffixes to countries
            suffix_country_map = {
                '.TO': 'Canada', '.L': 'UK', '.T': 'Japan', '.HK': 'Hong Kong',
                '.SS': 'China', '.SZ': 'China', '.PA': 'France', '.DE': 'Germany',
                '.AS': 'Netherlands', '.BR': 'Brazil'
            }
            for suffix, cntry in suffix_country_map.items():
                if ticker.endswith(suffix):
                    country_name = cntry
                    break
        
        return {
            'is_international': is_international,
            'country': country_name,
            'exchange': exchange_name
        }
    except Exception:
        # If we can't process info, check suffix only
        international_suffixes = ['.TO', '.L', '.T', '.HK', '.SS', '.SZ', '.PA', '.DE', '.AS', '.BR']
        has_suffix = any(ticker.endswith(suffix) for suffix in international_suffixes)
        if has_suffix:
            suffix_map = {
                '.TO': ('TSX', 'Canada'), '.L': ('LSE', 'UK'), '.T': ('TSE', 'Japan'),
                '.HK': ('HKEX', 'Hong Kong'), '.SS': ('SSE', 'China'), '.SZ': ('SZSE', 'China'),
                '.PA': ('Euronext Paris', 'France'), '.DE': ('XETR', 'Germany'),
                '.AS': ('Euronext Amsterdam', 'Netherlands'), '.BR': ('B3', 'Brazil')
            }
            for suffix, (ex, cntry) in suffix_map.items():
                if ticker.endswith(suffix):
                    return {'is_international': True, 'country': cntry, 'exchange': ex}
        return {'is_international': False, 'country': None, 'exchange': None}

def get_sustainable_etfs(n: int = 10, date_seed: Optional[str] = None) -> list:
    """
    Get sustainable energy ETFs. Uses a predefined list of known sustainable ETFs.
    """
    # Predefined list of sustainable energy/ESG ETFs
    sustainable_etf_list = [
        "ICLN", "QCLN", "PBW", "TAN", "FAN", "PBD", "ACES", "SMOG", "CNRG", "RNRG",
        "ERTH", "GRID", "FAN", "GEX", "YLCO", "RAYS", "ENRG", "ERTH", "GRID", "FAN",
        "ESG", "ESGD", "ESGE", "ESGU", "SUSL", "DSI", "ESGV", "ESG", "SUSL", "DSI",
        "ESGD", "ESGE", "ESGU", "ESGV", "SUSL", "DSI", "ESG", "SUSL", "DSI", "ESGV"
    ]
    
    # Remove duplicates while preserving order
    unique = []
    for etf in sustainable_etf_list:
        if etf not in unique:
            unique.append(etf)
    
    # Get top 200 for location filtering
    top_200 = unique[:200] if len(unique) >= 200 else unique
    # Get top 50 for theme filtering
    top_50 = unique[:50] if len(unique) >= 50 else unique
    
    # Use date as seed to select different ETFs each day
    if date_seed:
        import hashlib
        seed = int(hashlib.md5(date_seed.encode()).hexdigest(), 16) % (2**32)
        np.random.seed(seed)
        selected = np.random.choice(unique, size=min(n, len(unique)), replace=False).tolist()
    else:
        selected = unique[:n]
    
    # Check themes for top 50
    theme_aligned_in_top50 = []
    for ticker in top_50:
        themes = check_theme_alignment(ticker)
        if themes['urban_development'] or themes['community_support']:
            theme_aligned_in_top50.append(ticker)
    
    # Check locations for top 200
    location_aligned_in_top200 = []
    for ticker in top_200:
        location = check_location(ticker)
        if location['detroit'] or location['philadelphia']:
            location_aligned_in_top200.append(ticker)
    
    # Check which of selected top 10 have themes
    selected_with_themes = []
    selected_without_themes = []
    for ticker in selected:
        themes = check_theme_alignment(ticker)
        if themes['urban_development'] or themes['community_support']:
            selected_with_themes.append(ticker)
        else:
            selected_without_themes.append(ticker)
    
    # Check which of selected top 10 are from Detroit/Philadelphia
    selected_with_location = []
    selected_without_location = []
    for ticker in selected:
        location = check_location(ticker)
        if location['detroit'] or location['philadelphia']:
            selected_with_location.append(ticker)
        else:
            selected_without_location.append(ticker)
    
    # Replace lowest ranked without themes with theme-aligned from top 50
    if selected_without_themes and theme_aligned_in_top50:
        # Find theme-aligned tickers not already in selected
        available_themed = [t for t in theme_aligned_in_top50 if t not in selected]
        if available_themed:
            # Replace the last one without themes (lowest ranked)
            ticker_to_replace = selected_without_themes[-1]
            replacement = available_themed[0]  # Take first available
            idx = selected.index(ticker_to_replace)
            selected[idx] = replacement
            # Update lists after replacement
            selected_without_themes.remove(ticker_to_replace)
            themes = check_theme_alignment(replacement)
            if themes['urban_development'] or themes['community_support']:
                selected_with_themes.append(replacement)
            else:
                selected_without_themes.append(replacement)
            if replacement in selected_without_location:
                selected_without_location.remove(replacement)
            location = check_location(replacement)
            if location['detroit'] or location['philadelphia']:
                selected_with_location.append(replacement)
    
    # Replace lowest ranked without location with location-aligned from top 200
    if selected_without_location and location_aligned_in_top200:
        # Find location-aligned tickers not already in selected
        available_location = [t for t in location_aligned_in_top200 if t not in selected]
        if available_location:
            # Replace the last one without location (lowest ranked)
            ticker_to_replace = selected_without_location[-1]
            replacement = available_location[0]  # Take first available
            idx = selected.index(ticker_to_replace)
            selected[idx] = replacement
    
    # Ensure at least 3 international tickers
    international_in_selected = []
    domestic_in_selected = []
    for ticker in selected:
        intl_info = check_international(ticker)
        if intl_info['is_international']:
            international_in_selected.append(ticker)
        else:
            domestic_in_selected.append(ticker)
    
    # Find international tickers in the full list
    international_in_all = []
    for ticker in unique:
        intl_info = check_international(ticker)
        if intl_info['is_international']:
            international_in_all.append(ticker)
    
    # If we have less than 3 international, replace domestic ones
    min_international = 3
    while len(international_in_selected) < min_international and domestic_in_selected and international_in_all:
        # Find international tickers not already in selected
        available_international = [t for t in international_in_all if t not in selected]
        if available_international:
            # Replace the last domestic one (lowest ranked)
            ticker_to_replace = domestic_in_selected[-1]
            replacement = available_international[0]  # Take first available
            idx = selected.index(ticker_to_replace)
            selected[idx] = replacement
            domestic_in_selected.remove(ticker_to_replace)
            international_in_selected.append(replacement)
        else:
            break
    
    return selected

def fetch_price_data(tickers: list, start: str = "2020-01-01", end: Optional[str] = None, min_price: float = 5.0) -> pd.DataFrame:
    """
    Fetch price data for multiple tickers with error handling.
    Downloads tickers one at a time to avoid hanging on problematic tickers.
    Filters out tickers with price below min_price.
    """
    import time
    
    results = {}
    failed_tickers = []
    filtered_out = []
    
    def download_single_ticker(ticker):
        """Download a single ticker with timeout protection"""
        try:
            # Use a shorter timeout for individual downloads
            ticker_obj = yf.Ticker(ticker)
            # First check current price to filter
            info = _get_ticker_info_safe(ticker)
            if info:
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
    print(f"Downloading data for {len(tickers)} tickers (filtering price >= ${min_price})...")
    for i, ticker in enumerate(tickers, 1):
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
        time.sleep(0.1)
    
    if not results:
        raise ValueError("Failed to download data for any tickers. Check ticker symbols and network connection.")
    
    print(f"\nSummary:")
    print(f"  Successfully downloaded: {len(results)} ticker(s)")
    print(f"  Filtered out (price < ${min_price}): {len(filtered_out)} ticker(s)")
    if failed_tickers:
        print(f"  Failed downloads: {len(failed_tickers)} ticker(s)")
    
    # Combine all successful downloads into a single DataFrame
    combined = pd.DataFrame(results)
    return combined

def get_etf_kpis(ticker: str) -> Dict[str, Any]:
    """
    Get ETF-specific KPIs: expense ratio, AUM, tracking error, etc.
    """
    info = _get_ticker_info_safe(ticker)
    
    # Try to get price data for tracking error calculation
    tracking_error = np.nan
    try:
        prices = fetch_price_data([ticker], start="2020-01-01", min_price=0.0)  # No price filter for KPI calculation
        if ticker in prices.columns and not prices[ticker].empty:
            returns = pct_returns(prices[ticker])
            tracking_error = annualize_vol(returns) if not returns.empty else np.nan
    except Exception:
        pass
    
    if info is None:
        return {
            'ticker': ticker,
            'expense_ratio': np.nan,
            'aum': np.nan,
            'tracking_error': tracking_error,
            'ytd_return': np.nan,
            'beta': np.nan,
            'dividend_yield': np.nan,
            'name': ticker
        }
    
    try:
        return {
            'ticker': ticker,
            'expense_ratio': info.get('annualReportExpenseRatio', info.get('expenseRatio', np.nan)),
            'aum': info.get('totalAssets', np.nan),
            'tracking_error': tracking_error,
            'ytd_return': info.get('ytdReturn', np.nan),
            'beta': info.get('beta', np.nan),
            'dividend_yield': info.get('dividendYield', np.nan),
            'name': info.get('longName', ticker)
        }
    except Exception:
        return {
            'ticker': ticker,
            'expense_ratio': np.nan,
            'aum': np.nan,
            'tracking_error': tracking_error,
            'ytd_return': np.nan,
            'beta': np.nan,
            'dividend_yield': np.nan,
            'name': ticker
        }

def analyze_optimal_holding_period_etf(prices: pd.DataFrame, periods_per_year: int = 252) -> pd.DataFrame:
    """
    Analyzes optimal holding periods for each ETF based on historical performance.
    Uses ETF-specific KPIs in addition to return metrics.
    Returns a DataFrame with recommended holding periods and metrics.
    """
    returns = pct_returns(prices)
    results = []
    
    # Define holding periods in trading days
    holding_periods = {
        '1 month': 21,
        '3 months': 63,
        '6 months': 126,
        '1 year': 252,
        '2 years': 504
    }
    
    for ticker in prices.columns:
        ticker_returns = returns[ticker].dropna()
        if ticker_returns.empty:
            continue
        
        # Get ETF-specific KPIs
        etf_kpis = get_etf_kpis(ticker)
            
        best_sharpe = -np.inf
        best_period = None
        best_ann_return = 0
        best_ann_vol = 0
        
        for period_name, days in holding_periods.items():
            if len(ticker_returns) < days:
                continue
                
            # Calculate forward-looking returns: if you hold for X days, what's the return?
            ticker_prices = prices[ticker].dropna()
            if len(ticker_prices) < days + 1:
                continue
                
            # Calculate returns over the holding period (forward-looking)
            holding_returns = []
            for i in range(len(ticker_prices) - days):
                start_price = ticker_prices.iloc[i]
                end_price = ticker_prices.iloc[i + days]
                period_return = (end_price / start_price) - 1
                holding_returns.append(period_return)
            
            if not holding_returns:
                continue
                
            holding_returns_series = pd.Series(holding_returns)
            
            # Calculate metrics for this holding period
            # Annualize based on how many periods per year
            periods_per_year_for_holding = periods_per_year / days
            ann_return = holding_returns_series.mean() * periods_per_year_for_holding
            ann_vol = holding_returns_series.std(ddof=1) * math.sqrt(periods_per_year_for_holding)
            
            if ann_vol > 0:
                sharpe = ann_return / ann_vol
            else:
                sharpe = 0
                
            # Track best Sharpe ratio
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_period = period_name
                best_ann_return = ann_return
                best_ann_vol = ann_vol
        
        # Calculate overall metrics
        overall_ann_return = annualize_return(ticker_returns, periods_per_year)
        overall_ann_vol = annualize_vol(ticker_returns, periods_per_year)
        overall_sharpe = sharpe_ratio(ticker_returns, periods_per_year=periods_per_year)
        
        # Calculate max drawdown recovery time
        ticker_prices = prices[ticker].dropna()
        if not ticker_prices.empty:
            dd, peak_date, trough_date = max_drawdown(ticker_prices)
            if peak_date and trough_date:
                recovery_days = (ticker_prices.index[-1] - trough_date).days
            else:
                recovery_days = None
        else:
            recovery_days = None
        
        results.append({
            'Ticker': ticker,
            'ETF_Name': etf_kpis['name'],
            'Recommended_Holding_Period': best_period if best_period else 'N/A',
            'Best_Sharpe_Ratio': best_sharpe if best_sharpe != -np.inf else np.nan,
            'Best_Ann_Return': best_ann_return,
            'Best_Ann_Volatility': best_ann_vol,
            'Overall_Ann_Return': overall_ann_return,
            'Overall_Ann_Volatility': overall_ann_vol,
            'Overall_Sharpe_Ratio': overall_sharpe,
            'Max_Drawdown': dd if not ticker_prices.empty else np.nan,
            'Recovery_Days': recovery_days,
            'Expense_Ratio': etf_kpis['expense_ratio'],
            'AUM': etf_kpis['aum'],
            'Tracking_Error': etf_kpis['tracking_error'],
            'YTD_Return': etf_kpis['ytd_return'],
            'Beta': etf_kpis['beta'],
            'Dividend_Yield': etf_kpis['dividend_yield']
        })
    
    return pd.DataFrame(results)

if __name__ == "__main__":
    from datetime import datetime, timedelta
    
    # Use today's date to get different ETFs each day
    today = datetime.now().strftime("%Y-%m-%d")
    etfs = get_sustainable_etfs(10, date_seed=today)
    
    # Format ETFs with country/exchange info for international ones
    formatted_etfs = []
    for etf in etfs:
        intl_info = check_international(etf)
        if intl_info['is_international'] and intl_info['country'] and intl_info['exchange']:
            formatted_etfs.append(f"{etf}[{intl_info['country']},{intl_info['exchange']}]")
        else:
            formatted_etfs.append(etf)
    
    print(",".join(formatted_etfs))
    
    # Fetch historical data to analyze holding periods (with $5 minimum price filter)
    print("\nAnalyzing optimal holding periods...")
    start_date = (datetime.now() - timedelta(days=3*365)).strftime("%Y-%m-%d")
    prices = fetch_price_data(etfs, start=start_date, end=today, min_price=5.0)
    
    # Analyze optimal holding periods with ETF KPIs
    holding_analysis = analyze_optimal_holding_period_etf(prices)
    
    print("\n" + "="*80)
    print("RECOMMENDED HOLDING PERIODS FOR EACH ETF")
    print("="*80)
    print(holding_analysis[['Ticker', 'ETF_Name', 'Recommended_Holding_Period', 'Best_Sharpe_Ratio', 
                            'Best_Ann_Return', 'Best_Ann_Volatility', 'Expense_Ratio', 'AUM']].to_string(index=False))
    
    print("\n" + "="*80)
    print("DETAILED ANALYSIS WITH ETF KPIs")
    print("="*80)
    for _, row in holding_analysis.iterrows():
        print(f"\n{row['Ticker']} ({row['ETF_Name']}):")
        print(f"  Recommended Holding Period: {row['Recommended_Holding_Period']}")
        print(f"  Best Sharpe Ratio: {row['Best_Sharpe_Ratio']:.3f}")
        print(f"  Expected Annual Return: {row['Best_Ann_Return']*100:.2f}%")
        print(f"  Expected Annual Volatility: {row['Best_Ann_Volatility']*100:.2f}%")
        if pd.notna(row['Expense_Ratio']):
            print(f"  Expense Ratio: {row['Expense_Ratio']*100:.2f}%")
        if pd.notna(row['AUM']):
            print(f"  Assets Under Management: ${row['AUM']/1e9:.2f}B")
        if pd.notna(row['Tracking_Error']):
            print(f"  Tracking Error: {row['Tracking_Error']*100:.2f}%")
        if pd.notna(row['Max_Drawdown']):
            print(f"  Maximum Drawdown: {row['Max_Drawdown']*100:.2f}%")
        if pd.notna(row['Recovery_Days']):
            print(f"  Recovery Time: {row['Recovery_Days']} days")

