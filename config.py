# config.py
from datetime import time

# Account & Risk Guardrails ($5,000 baseline)
STARTING_CAPITAL = 5000.00
KILL_SWITCH_EQUITY = 4250.00      # Hard halt if account drops 15%
MAX_OPEN_POSITIONS = 3            # Max concurrent spreads (~$1,100-$1,215 max total risk)
MAX_RISK_PER_TRADE = 405.00       # $5.00 wide spread minus >= $0.95 credit = <= $405 risk
SPREAD_WIDTH = 5.00               # $5 between short put and long protective put
MIN_CREDIT_RECEIVED = 0.95        # Minimum $95 credit per $5-wide spread (19% of width)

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
MAX_SLIPPAGE_FROM_MID = 0.15      # Set to 0.15 for Sandbox delayed quotes; tighten to 0.06 in Production
SCAN_INTERVAL_SECONDS = 180       # Scan watchlist every 3 minutes

# U.S. Eastern Time Windows
ENTRY_START_TIME = time(10, 0)    # Skip noisy 9:30-10:00 AM ET open
ENTRY_END_TIME = time(15, 30)     # Stop opening new trades 30 mins before close
EXIT_START_TIME = time(9, 35)
EXIT_END_TIME = time(15, 55)

# 50 High-Liquidity Optionable Stocks Grouped by Sector (Max 1 active trade per sector)
# Replaced BRK.B (dot symbol breaks option chain lookup) and ultra-high-priced BKNG/KLAC (no $5 strikes)
WATCHLIST_BY_SECTOR = {
    "Semiconductors": ["NVDA", "TSM", "AVGO", "TXN", "AMD", "ADI", "QCOM", "MU"],         # 8
    "MegaCap_Tech": ["AAPL", "MSFT", "META", "GOOGL", "PLTR", "PANW"],                    # 6
    "Consumer_Discretionary": ["AMZN", "TSLA", "HD", "MCD", "TJX", "SBUX", "NKE"],        # 7
    "Financials": ["JPM", "C", "V", "MA", "BAC", "GS", "MS"],                             # 7
    "Healthcare": ["LLY", "JNJ", "ABBV", "UNH", "MRK", "TMO", "AMGN"],                    # 7
    "Energy": ["XOM", "CVX", "COP", "MPC", "VLO"],                                        # 5
    "Industrials": ["GE", "CAT", "RTX", "GEV", "DE", "UNP"],                              # 6
    "Communication_Media": ["NFLX", "DIS", "CMCSA", "VZ"]                                 # 4
}

TICKER_TO_SECTOR = {
    ticker: sector
    for sector, tickers in WATCHLIST_BY_SECTOR.items()
    for ticker in tickers
}
ALL_TICKERS = list(TICKER_TO_SECTOR.keys())