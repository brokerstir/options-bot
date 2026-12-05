# config.py
from datetime import time

# Account & Risk Guardrails ($5,000 baseline)
STARTING_CAPITAL = 5000.00
KILL_SWITCH_EQUITY = 4250.00      # Hard halt if account drops 15%
MAX_OPEN_POSITIONS = 3            # Max concurrent spreads (~$1,050-$1,125 max total risk)
MAX_RISK_PER_TRADE = 375.00       # $5.00 wide spread minus >= $1.25 credit = <= $375 risk
SPREAD_WIDTH = 5.00               # $5 between short put and long protective put
MIN_CREDIT_RECEIVED = 1.25        # Minimum $125 credit per $5-wide spread (25% of width)

# Entry Technical & Volatility Thresholds
RSI_PERIOD = 14
RSI_OVERSOLD_THRESHOLD = 32.0     # Trigger only on sharp pullbacks
MIN_IV_RANK = 45.0                # Require elevated option premiums (IVR >= 45)
TARGET_DTE_MIN = 30
TARGET_DTE_MAX = 45
TARGET_SHORT_DELTA = -0.25        # ~75% probability of expiring OTM
DELTA_TOLERANCE = 0.06            # Accept short puts between -0.19 and -0.31 delta

# Market Circuit Breaker (Blocks entries if SPY or QQQ moves > 1.5x 14-day ATR)
MARKET_ATR_MULTIPLIER = 1.5

# Exit Rules
TAKE_PROFIT_PCT = 0.50            # Close at 50% of max profit
STOP_LOSS_MULTIPLE = 2.0          # Close if spread cost reaches 2.0x initial credit (100% loss)
TIME_STOP_DTE = 14                # Close any remaining position at 14 DTE

# Execution & Walking Loop
WALK_INTERVAL_SECONDS = 10
WALK_STEP_DOLLARS = 0.01
MAX_SLIPPAGE_FROM_MID = 0.06      # Never concede more than $0.06 below midpoint
SCAN_INTERVAL_SECONDS = 180       # Scan watchlist every 3 minutes

# U.S. Eastern Time Windows
ENTRY_START_TIME = time(10, 0)    # Skip noisy 9:30-10:00 AM ET open
ENTRY_END_TIME = time(15, 30)     # Stop opening new trades 30 mins before close
EXIT_START_TIME = time(9, 35)
EXIT_END_TIME = time(15, 55)

# 50 High-Liquidity Optionable Stocks Grouped by Sector (Max 1 active trade per sector)
WATCHLIST_BY_SECTOR = {
    "Semiconductors": ["NVDA", "AMD", "AVGO", "MU", "QCOM", "INTC", "AMAT", "TSM"],
    "MegaCap_Tech": ["AAPL", "MSFT", "GOOGL", "META", "ORCL", "CRM", "ADBE", "CSCO"],
    "Consumer_Discretionary": ["AMZN", "TSLA", "HD", "NKE", "MCD", "SBUX", "LOW", "BKNG"],
    "Financials": ["JPM", "BAC", "GS", "MS", "WFC", "C", "V", "MA"],
    "Healthcare": ["UNH", "LLY", "JNJ", "ABBV", "MRK", "PFE", "TMO"],
    "Energy_Industrials": ["XOM", "CVX", "COP", "CAT", "BA", "GE", "UPS"],
    "Communication_Media": ["NFLX", "DIS", "CMCSA", "T"]
}

TICKER_TO_SECTOR = {
    ticker: sector
    for sector, tickers in WATCHLIST_BY_SECTOR.items()
    for ticker in tickers
}
ALL_TICKERS = list(TICKER_TO_SECTOR.keys())