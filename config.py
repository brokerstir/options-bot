# config.py
import os
from datetime import time
from dotenv import load_dotenv

load_dotenv()

# Environment Isolation (Sandbox vs. Production)
TRADIER_ENV = os.getenv("TRADIER_ENV", "sandbox").strip().lower()
IS_SANDBOX = (TRADIER_ENV == "sandbox")
TRADIER_BASE_URL = (
    "https://sandbox.tradier.com/v1"
    if IS_SANDBOX
    else "https://api.tradier.com/v1"
)
# Optional hybrid market-data endpoint (read-only /markets/* GETs; defaults to TRADIER_BASE_URL)
TRADIER_DATA_BASE_URL = os.getenv("TRADIER_DATA_BASE_URL", "").strip().rstrip("/") or TRADIER_BASE_URL

# Account & Risk Guardrails ($5,000 baseline)
STARTING_CAPITAL = 5000.00
KILL_SWITCH_EQUITY = 4250.00      # Hard halt if account drops 15%
MAX_OPEN_POSITIONS = 3            # Max concurrent spreads (<= $750 / 15% max simultaneous risk)
MAX_RISK_PER_TRADE = 250.00       # Max risk per 1-lot spread (<= $250 = 5% of $5,000 baseline)
SPREAD_WIDTH_MIN = 2.00           # Minimum protective put distance below short put ($2.00)
SPREAD_WIDTH_MAX = 5.00           # Maximum / target protective put distance below short put ($5.00)
MIN_CREDIT_PCT_OF_WIDTH = 0.15    # Require credit >= 15% of actual spread width
MAX_SPREAD_BID_ASK = 1.25 if IS_SANDBOX else 0.25  # Delayed-quote tolerance isolated to Sandbox

# Entry Technical & Volatility Thresholds
RSI_PERIOD = 14
RSI_OVERSOLD_THRESHOLD = 46.0     # Trigger on healthy pullbacks in uptrends (Spot > SMA200)
SMA200_ATR_BUFFER_MULT = 0.5      # Require Spot >= SMA200 + 0.5 * ATR14
SMA200_SLOPE_LOOKBACK = 5         # Require SMA200_today >= SMA200_5d_ago
REQUIRE_SHORT_BELOW_SMA200 = False # Filter candidate short puts to strike <= SMA200
MIN_IV_RANK = 20.0                # Require elevated option premiums (252d HV percentile >= 20)
TARGET_DTE_MIN = 30
TARGET_DTE_MAX = 45
TARGET_SHORT_DELTA = -0.25        # ~75% probability of expiring OTM
DELTA_TOLERANCE = 0.06            # Accept short puts between -0.19 and -0.31 delta

# Bear Call Credit Spreads (Live Execution in Sandbox; Shadow Fallback Otherwise)
ENABLE_LIVE_BEAR_CALLS = True if IS_SANDBOX else False
BEAR_CALL_SHADOW_ENABLED = True   # Fallback log for non-whitelisted symbols, prod mode, or post-daily-cap signals
BEAR_CALL_RSI_OVERBOUGHT = 54.0   # Trigger Bear Call on bounces in downtrends (Spot <= SMA200 - 0.5*ATR14)
BEAR_CALL_TARGET_SHORT_DELTA = 0.25  # ~75% probability of expiring OTM (+0.19 to +0.31 call delta)
BEAR_CALL_ALLOWED_SYMBOLS = (
    "SPY", "IWM",
    "XLF", "KRE", "XLB",
    "XLE", "GLD", "SLV", "GDX",
    "TLT", "IEF", "XLV",
    "XLP",
    "HYG", "XLRE",
    "EFA", "EEM", "FXI",
)

# Market Circuit Breaker (Blocks entries if SPY or QQQ moves > 1.5x 14-day ATR against direction)
MARKET_ATR_MULTIPLIER = 1.5

# Exit Rules
TAKE_PROFIT_PCT = 0.50            # Close at 50% of max profit
STOP_LOSS_MULTIPLE = 2.0          # Close if spread mid-price reaches 2.0x initial credit (100% loss)
STOP_LOSS_CONFIRM_SCANS = 2       # Bull Puts: require 2 consecutive scan confirmations before stop-loss exit
BEAR_CALL_STOP_LOSS_CONFIRM_SCANS = 1  # Bear Calls: 1-scan stop-loss cut to cap bear-rally drawdowns
TIME_STOP_DTE = 21                # Close any remaining position at 21 DTE before late-cycle gamma acceleration

# Execution & Walking Loop
WALK_INTERVAL_SECONDS = 10
WALK_STEP_DOLLARS = 0.02 if IS_SANDBOX else 0.01
MAX_SLIPPAGE_FROM_MID = 0.25 if IS_SANDBOX else 0.06  # Delayed-quote walking room isolated to Sandbox
EXIT_MAX_CHASE = 0.25             # Risk exits walk the debit up to close_cost + $0.25 before re-trying next scan

# Option chains on these underlyings quote in $0.05 increments; limits must be nickel-rounded
NICKEL_TICK_SYMBOLS = set()

# Shared Macro News Digest (fetched at most once every 45 minutes across the entire ETF watchlist)
MACRO_NEWS_QUERIES = ["Federal Reserve", "inflation", "stock market"]
MACRO_CACHE_TTL_MINUTES = 45
MACRO_ERROR_COOLDOWN_MINUTES = 15 # Fail-closed cooldown after FreeNewsAPI errors / HTTP 429

# Plain-English industry/asset search terms for FreeNewsAPI in_title queries across all 26 ETFs
TICKER_NEWS_QUERY = {
    "SPY": "S&P 500",
    "QQQ": "Nasdaq",
    "IWM": "small cap stocks",
    "SMH": "semiconductor",
    "SOXX": "chipmakers",
    "XLK": "tech stocks",
    "XLY": "consumer spending",
    "XLC": "communication services stocks",
    "XLF": "bank stocks",
    "KRE": "regional banks",
    "XLI": "industrials",
    "XLB": "materials stocks",
    "XLE": "crude oil",
    "GLD": "gold prices",
    "SLV": "silver prices",
    "GDX": "gold miners",
    "TLT": "Treasury yields",
    "IEF": "Treasury yields",
    "XLV": "healthcare stocks",
    "XLP": "consumer staples",
    "XLU": "utility stocks",
    "HYG": "high yield corporate bonds",
    "XLRE": "real estate REITs",
    "EFA": "international developed stocks",
    "EEM": "emerging markets stocks",
    "FXI": "China stocks",
}
SCAN_INTERVAL_SECONDS = 180       # Scan watchlist every 3 minutes

# U.S. Eastern Time Windows
ENTRY_START_TIME = time(10, 0)    # Skip noisy 9:30-10:00 AM ET open
ENTRY_END_TIME = time(15, 30)     # Stop opening new trades 30 mins before close
EXIT_START_TIME = time(9, 35)
EXIT_END_TIME = time(15, 55)

# 22 High-Liquidity Optionable ETFs Grouped by Macro/Sector Bucket (Max 1 active trade per bucket)
# Pruned 10-year structural underperformers: QQQ, XLY, XLI, XLU
WATCHLIST_BY_SECTOR = {
    "Broad_Index": ["SPY", "IWM"],                      # Core U.S. large-cap & small-cap index liquidity
    "Semiconductors": ["SMH", "SOXX"],                  # High-beta chip leaders with rich option premiums
    "Tech_Growth": ["XLK", "XLC"],                      # Mega-cap Tech & Communication Services
    "Cyclicals_Value": ["XLF", "KRE", "XLB"],           # Financials, Regional Banks, Materials
    "Commodities_Energy": ["XLE", "GLD", "SLV", "GDX"], # Energy, Gold, Silver, Gold Miners
    "Rates_Defensive": ["TLT", "IEF", "XLV"],           # Treasuries & Healthcare (low equity beta)
    "Defensive_Equities": ["XLP"],                      # Consumer Staples
    "Credit_RealEstate": ["HYG", "XLRE"],               # High Yield Credit & Real Estate REITs
    "International": ["EFA", "EEM", "FXI"],             # Developed ex-US, Emerging Markets, China Large-Cap
}

TICKER_TO_SECTOR = {
    ticker: sector
    for sector, tickers in WATCHLIST_BY_SECTOR.items()
    for ticker in tickers
}
ALL_TICKERS = list(TICKER_TO_SECTOR.keys())

# Cross-Bucket Correlation Caps & Daily Entry Pace
CORRELATION_GROUPS = {
    "SMH": "US_Tech_Growth",
    "SOXX": "US_Tech_Growth",
    "XLK": "US_Tech_Growth",
    "XLC": "US_Tech_Growth",
}
MAX_OPEN_PER_CORRELATION_GROUP = 1
MAX_NEW_ENTRIES_PER_DAY = 1