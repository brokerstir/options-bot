# bot.py
import os
import time
import json
import sqlite3
import logging
from datetime import datetime, date, timedelta
import pytz
import requests
import numpy as np
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
import config

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("bot.log"), logging.StreamHandler()]
)
log = logging.getLogger("BullPutBot")

ET = pytz.timezone("America/New_York")


# ==============================================================================
# 1. LOCAL SQLITE STATE STORE (Caches AI Vetoes & Tracks Entry Credits/Sectors)
# ==============================================================================
class StateDB:
    def __init__(self, db_path="bot_state.db"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_tables()

    def _init_tables(self):
        cur = self.conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS ai_vetoes (
                trade_date TEXT,
                symbol TEXT,
                veto INTEGER,
                reason TEXT,
                PRIMARY KEY (trade_date, symbol)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS active_spreads (
                symbol TEXT PRIMARY KEY,
                sector TEXT,
                expiration TEXT,
                short_symbol TEXT,
                long_symbol TEXT,
                quantity INTEGER,
                entry_credit REAL,
                tp_order_id TEXT,
                opened_at TEXT
            )
        """)
        self.conn.commit()

    def get_cached_veto(self, symbol: str):
        today = datetime.now(ET).strftime("%Y-%m-%d")
        cur = self.conn.cursor()
        cur.execute(
            "SELECT veto, reason FROM ai_vetoes WHERE trade_date=? AND symbol=?",
            (today, symbol)
        )
        row = cur.fetchone()
        return (bool(row[0]), row[1]) if row else None

    def save_veto(self, symbol: str, veto: bool, reason: str):
        today = datetime.now(ET).strftime("%Y-%m-%d")
        cur = self.conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO ai_vetoes VALUES (?, ?, ?, ?)",
            (today, symbol, int(veto), reason)
        )
        self.conn.commit()

    def get_active_spreads(self) -> list[dict]:
        cur = self.conn.cursor()
        cur.execute("SELECT * FROM active_spreads")
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def add_spread(self, data: dict):
        cur = self.conn.cursor()
        cur.execute("""
            INSERT OR REPLACE INTO active_spreads
            (symbol, sector, expiration, short_symbol, long_symbol, quantity, entry_credit, tp_order_id, opened_at)
            VALUES (:symbol, :sector, :expiration, :short_symbol, :long_symbol, :quantity, :entry_credit, :tp_order_id, :opened_at)
        """, data)
        self.conn.commit()

    def remove_spread(self, symbol: str):
        cur = self.conn.cursor()
        cur.execute("DELETE FROM active_spreads WHERE symbol=?", (symbol,))
        self.conn.commit()


# ==============================================================================
# 2. TRADIER REST API CLIENT
# ==============================================================================
class TradierClient:
    def __init__(self):
        env = os.getenv("TRADIER_ENV", "sandbox").lower()
        self.base_url = (
            "https://api.tradier.com/v1"
            if env == "production"
            else "https://sandbox.tradier.com/v1"
        )
        self.account_id = os.getenv("TRADIER_ACCOUNT_ID")
        self.headers = {
            "Authorization": f"Bearer {os.getenv('TRADIER_ACCESS_TOKEN')}",
            "Accept": "application/json"
        }
        log.info(f"Initialized TradierClient in {env.upper()} mode ({self.base_url})")

    def _get(self, path: str, params: dict = None) -> dict:
        resp = requests.get(f"{self.base_url}{path}", headers=self.headers, params=params, timeout=15)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, data: dict) -> dict:
        resp = requests.post(f"{self.base_url}{path}", headers=self.headers, data=data, timeout=15)
        resp.raise_for_status()
        return resp.json()

    def _put(self, path: str, data: dict) -> dict:
        resp = requests.put(f"{self.base_url}{path}", headers=self.headers, data=data, timeout=15)
        resp.raise_for_status()
        return resp.json()

    def _delete(self, path: str) -> dict:
        resp = requests.delete(f"{self.base_url}{path}", headers=self.headers, timeout=15)
        resp.raise_for_status()
        return resp.json()

    def get_market_state(self) -> str:
        data = self._get("/markets/clock")
        return data.get("clock", {}).get("state", "closed")

    def get_account_equity(self) -> float:
        data = self._get(f"/accounts/{self.account_id}/balances")
        balances = data.get("balances", {})
        return float(balances.get("total_equity", 0.0))

    def get_quotes(self, symbols: list[str]) -> dict:
        data = self._get("/markets/quotes", {"symbols": ",".join(symbols), "greeks": "false"})
        quotes = data.get("quotes", {}).get("quote", [])
        if isinstance(quotes, dict):
            quotes = [quotes]
        return {q["symbol"]: q for q in quotes}

    def get_history(self, symbol: str, days: int = 380) -> pd.DataFrame:
        start = (date.today() - timedelta(days=days)).strftime("%Y-%m-%d")
        data = self._get("/markets/history", {"symbol": symbol, "interval": "daily", "start": start})
        day_list = data.get("history", {})
        if not day_list or "day" not in day_list:
            return pd.DataFrame()
        df = pd.DataFrame(day_list["day"])
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df.dropna().reset_index(drop=True)

    def get_expirations(self, symbol: str) -> list[str]:
        data = self._get("/markets/options/expirations", {"symbol": symbol, "includeAllRoots": "false"})
        exp = data.get("expirations", {})
        if not exp or "expiration" not in exp:
            return []
        dates = exp["expiration"]
        return [dates] if isinstance(dates, str) else dates

    def get_option_chain(self, symbol: str, expiration: str) -> list[dict]:
        data = self._get(
            "/markets/options/chains",
            {"symbol": symbol, "expiration": expiration, "greeks": "true"}
        )
        options = data.get("options", {})
        if not options or "option" not in options:
            return []
        opts = options["option"]
        return [opts] if isinstance(opts, dict) else opts

    def get_order_status(self, order_id: str) -> dict:
        data = self._get(f"/accounts/{self.account_id}/orders/{order_id}")
        return data.get("order", {})

    def place_multileg_order(
        self,
        underlying: str,
        order_type: str,  # "credit" to open, "debit" to close
        duration: str,    # "day" or "gtc"
        limit_price: float,
        leg0_symbol: str,
        leg0_side: str,
        leg1_symbol: str,
        leg1_side: str,
        quantity: int = 1,
        tag: str = "bull_put_bot"
    ) -> str:
        payload = {
            "class": "multileg",
            "symbol": underlying,
            "type": order_type,
            "duration": duration,
            "price": f"{limit_price:.2f}",
            "option_symbol[0]": leg0_symbol,
            "side[0]": leg0_side,
            "quantity[0]": str(quantity),
            "option_symbol[1]": leg1_symbol,
            "side[1]": leg1_side,
            "quantity[1]": str(quantity),
            "tag": tag
        }
        res = self._post(f"/accounts/{self.account_id}/orders", payload)
        return str(res.get("order", {}).get("id", ""))

    def modify_order_price(self, order_id: str, order_type: str, duration: str, new_price: float):
        self._put(
            f"/accounts/{self.account_id}/orders/{order_id}",
            {"type": order_type, "duration": duration, "price": f"{new_price:.2f}"}
        )

    def cancel_order(self, order_id: str):
        self._delete(f"/accounts/{self.account_id}/orders/{order_id}")


# ==============================================================================
# 3. QUANTITATIVE INDICATORS & AI NEWS VETO
# ==============================================================================
def compute_rsi(closes: pd.Series, period: int = 14) -> float:
    delta = closes.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1])


def compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return float(tr.rolling(period).mean().iloc[-1])


def compute_iv_rank(df: pd.DataFrame, current_atm_iv: float) -> float:
    """Approximates 52-week IV Rank by comparing live ATM mid_iv against the 1-year rolling HV range."""
    log_ret = np.log(df["close"] / df["close"].shift(1))
    rolling_hv = log_ret.rolling(20).std() * np.sqrt(252)
    hv_valid = rolling_hv.dropna().tail(252)
    if hv_valid.empty or current_atm_iv <= 0:
        return 0.0
    hv_min, hv_max = float(hv_valid.min()), float(hv_valid.max())
    if hv_max <= hv_min:
        return 50.0
    ivr = ((current_atm_iv - hv_min) / (hv_max - hv_min)) * 100.0
    return float(np.clip(ivr, 0.0, 100.0))


class AINewsFilter:
    def __init__(self, db: StateDB):
        self.db = db
        self.news_key = os.getenv("NEWS_API_KEY")
        self.ai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def _fetch_recent_headlines(self, symbol: str) -> list[str]:
        if not self.news_key:
            return []
        since = (datetime.utcnow() - timedelta(hours=48)).strftime("%Y-%m-%dT%H:%M:%SZ")
        url = "https://newsapi.org/v2/everything"
        params = {
            "q": f'"{symbol}" AND (stock OR earnings OR SEC OR CEO OR guidance OR downgrade)',
            "from": since,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": 8,
            "apiKey": self.news_key
        }
        try:
            r = requests.get(url, params=params, timeout=10)
            r.raise_for_status()
            articles = r.json().get("articles", [])
            return [f"- {a['title']}: {a.get('description') or ''}" for a in articles]
        except Exception as e:
            log.warning(f"NewsAPI fetch failed for {symbol}: {e}")
            return []

    def should_veto(self, symbol: str) -> tuple[bool, str]:
        cached = self.db.get_cached_veto(symbol)
        if cached is not None:
            return cached

        headlines = self._fetch_recent_headlines(symbol)
        if not headlines:
            # Fail-safe: if no breaking headlines are returned, allow technical signal
            self.db.save_veto(symbol, False, "No adverse headlines found in past 48h.")
            return False, "No adverse headlines found in past 48h."

        prompt = (
            f"You are a risk-management filter for a mean-reversion options trading bot considering selling "
            f"a Bull Put Credit Spread on {symbol} after a recent price drop.\n"
            f"Review these headlines from the past 48 hours:\n" + "\n".join(headlines) + "\n\n"
            f"VETO (true) ONLY if the drop is driven by a fundamental shock: upcoming/just-released earnings "
            f"within 48h, guidance cut, CEO/CFO resignation, SEC/DOJ investigation, fraud, product recall, "
            f"or FDA rejection. ALLOW (false) if the drop is normal market pullback, sector sympathy, or routine noise.\n"
            f'Respond strictly in JSON: {{"veto": boolean, "reason": "short 1-sentence explanation"}}'
        )
        try:
            resp = self.ai_client.chat.completions.create(
                model=self.model,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            parsed = json.loads(resp.choices[0].message.content)
            veto = bool(parsed.get("veto", True))
            reason = str(parsed.get("reason", "AI veto triggered"))
            self.db.save_veto(symbol, veto, reason)
            return veto, reason
        except Exception as e:
            log.error(f"AI Veto call failed for {symbol}: {e}")
            return True, f"Fail-closed due to AI API error: {e}"


# ==============================================================================
# 4. EXECUTION & POSITION MANAGEMENT ENGINE
# ==============================================================================
class BullPutBot:
    def __init__(self):
        self.db = StateDB()
        self.tradier = TradierClient()
        self.ai_filter = AINewsFilter(self.db)

    def check_kill_switch(self) -> bool:
        equity = self.tradier.get_account_equity()
        if equity > 0 and equity < config.KILL_SWITCH_EQUITY:
            log.critical(f"KILL SWITCH TRIGGERED: Equity ${equity:.2f} < ${config.KILL_SWITCH_EQUITY:.2f}. Halting bot.")
            return True
        return False

    def market_circuit_breaker_tripped(self) -> bool:
        quotes = self.tradier.get_quotes(["SPY", "QQQ"])
        for idx in ["SPY", "QQQ"]:
            q = quotes.get(idx, {})
            df = self.tradier.get_history(idx, days=40)
            if df.empty or not q:
                continue
            atr = compute_atr(df, 14)
            intraday_move = abs(float(q.get("last", 0)) - float(q.get("prevclose", 0)))
            if atr > 0 and intraday_move > (config.MARKET_ATR_MULTIPLIER * atr):
                log.warning(f"Market circuit breaker tripped: {idx} moved ${intraday_move:.2f} (> 1.5x ATR ${atr:.2f})")
                return True
        return False

    def select_bull_put_spread(self, symbol: str, spot_price: float, df_hist: pd.DataFrame):
        expirations = self.tradier.get_expirations(symbol)
        today = date.today()
        valid_exps = []
        for exp_str in expirations:
            dte = (datetime.strptime(exp_str, "%Y-%m-%d").date() - today).days
            if config.TARGET_DTE_MIN <= dte <= config.TARGET_DTE_MAX:
                valid_exps.append((abs(dte - 37), exp_str))
        if not valid_exps:
            return None

        _, target_exp = sorted(valid_exps)[0]
        chain = self.tradier.get_option_chain(symbol, target_exp)
        puts = [o for o in chain if o.get("option_type") == "put" and o.get("greeks")]
        if not puts:
            return None

        # Check ATM Implied Volatility Rank
        atm_put = min(puts, key=lambda x: abs(float(x["strike"]) - spot_price))
        atm_iv = float(atm_put["greeks"].get("mid_iv", 0.0))
        ivr = compute_iv_rank(df_hist, atm_iv)
        if ivr < config.MIN_IV_RANK:
            log.info(f"{symbol}: Skipping — IV Rank {ivr:.1f} < {config.MIN_IV_RANK}")
            return None

        # Find short put near TARGET_SHORT_DELTA (-0.25)
        short_candidates = []
        for p in puts:
            delta = float(p["greeks"].get("delta", 0.0))
            if abs(delta - config.TARGET_SHORT_DELTA) <= config.DELTA_TOLERANCE:
                short_candidates.append((abs(delta - config.TARGET_SHORT_DELTA), p))
        if not short_candidates:
            return None

        short_put = sorted(short_candidates, key=lambda x: x[0])[0][1]
        short_strike = float(short_put["strike"])
        target_long_strike = short_strike - config.SPREAD_WIDTH

        long_matches = [p for p in puts if abs(float(p["strike"]) - target_long_strike) < 0.01]
        if not long_matches:
            return None
        long_put = long_matches[0]

        # Calculate natural spread bid/ask & midpoint credit
        spread_bid = float(short_put["bid"]) - float(long_put["ask"])
        spread_ask = float(short_put["ask"]) - float(long_put["bid"])
        mid_credit = round((spread_bid + spread_ask) / 2.0, 2)
        max_loss = (config.SPREAD_WIDTH - mid_credit) * 100.0

        if mid_credit < config.MIN_CREDIT_RECEIVED or max_loss > config.MAX_RISK_PER_TRADE:
            log.info(f"{symbol}: Skipping — Credit ${mid_credit:.2f} / MaxLoss ${max_loss:.0f} outside limits.")
            return None

        return {
            "symbol": symbol,
            "expiration": target_exp,
            "short_put": short_put,
            "long_put": long_put,
            "mid_credit": mid_credit,
            "ivr": ivr
        }

    def walk_and_fill_spread(self, candidate: dict) -> float | None:
        """Places a multi-leg credit limit order at midpoint and walks down $0.01 every 10s until filled."""
        sym = candidate["symbol"]
        short_sym = candidate["short_put"]["symbol"]
        long_sym = candidate["long_put"]["symbol"]
        start_price = candidate["mid_credit"]
        min_acceptable = max(config.MIN_CREDIT_RECEIVED, round(start_price - config.MAX_SLIPPAGE_FROM_MID, 2))

        current_price = start_price
        order_id = self.tradier.place_multileg_order(
            underlying=sym,
            order_type="credit",
            duration="day",
            limit_price=current_price,
            leg0_symbol=short_sym,
            leg0_side="sell_to_open",
            leg1_symbol=long_sym,
            leg1_side="buy_to_open",
            quantity=1
        )
        if not order_id:
            return None

        log.info(f"{sym}: Submitted Bull Put Spread order {order_id} @ ${current_price:.2f} credit")

        while True:
            time.sleep(config.WALK_INTERVAL_SECONDS)
            status_obj = self.tradier.get_order_status(order_id)
            status = status_obj.get("status", "")

            if status == "filled":
                avg_fill = float(status_obj.get("avg_fill_price", current_price))
                log.info(f"{sym}: FILLED order {order_id} @ ${avg_fill:.2f} credit!")
                return avg_fill

            if status in ("canceled", "rejected", "expired"):
                log.warning(f"{sym}: Order {order_id} ended with status '{status}'")
                return None

            next_price = round(current_price - config.WALK_STEP_DOLLARS, 2)
            if next_price < min_acceptable:
                log.info(f"{sym}: Slippage cap reached (${min_acceptable:.2f}). Canceling unfilled order {order_id}.")
                self.tradier.cancel_order(order_id)
                return None

            current_price = next_price
            log.info(f"{sym}: Walking limit credit down to ${current_price:.2f}...")
            self.tradier.modify_order_price(order_id, "credit", "day", current_price)

    def manage_exits(self):
        """Checks GTC 50% profit orders and enforces 2x stop-loss and 14-DTE time-stop."""
        active = self.db.get_active_spreads()
        if not active:
            return

        today = date.today()
        for pos in active:
            sym = pos["symbol"]
            tp_id = pos["tp_order_id"]

            # 1. Check if GTC 50% take-profit order already filled
            if tp_id:
                tp_status = self.tradier.get_order_status(tp_id).get("status", "")
                if tp_status == "filled":
                    log.info(f"{sym}: 50% Take-Profit GTC order {tp_id} FILLED! Removing active position.")
                    self.db.remove_spread(sym)
                    continue

            # 2. Check current spread mark price for Stop-Loss or 14-DTE Time-Stop
            quotes = self.tradier.get_quotes([pos["short_symbol"], pos["long_symbol"]])
            q_short = quotes.get(pos["short_symbol"], {})
            q_long = quotes.get(pos["long_symbol"], {})
            if not q_short or not q_long:
                continue

            # Cost to buy back the spread (buy short put at ask, sell long put at bid)
            close_cost = float(q_short.get("ask", 0)) - float(q_long.get("bid", 0))
            stop_trigger = pos["entry_credit"] * config.STOP_LOSS_MULTIPLE
            dte_remaining = (datetime.strptime(pos["expiration"], "%Y-%m-%d").date() - today).days

            if close_cost >= stop_trigger or dte_remaining <= config.TIME_STOP_DTE:
                reason = f"STOP-LOSS (${close_cost:.2f} >= ${stop_trigger:.2f})" if close_cost >= stop_trigger else f"TIME-STOP ({dte_remaining} DTE)"
                log.warning(f"{sym}: Triggering {reason}. Canceling GTC TP {tp_id} and closing spread...")
                if tp_id:
                    self.tradier.cancel_order(tp_id)
                    time.sleep(1)
                self.tradier.place_multileg_order(
                    underlying=sym,
                    order_type="debit",
                    duration="day",
                    limit_price=round(close_cost + 0.05, 2),
                    leg0_symbol=pos["short_symbol"],
                    leg0_side="buy_to_close",
                    leg1_symbol=pos["long_symbol"],
                    leg1_side="sell_to_close",
                    quantity=pos["quantity"],
                    tag="risk_exit"
                )
                self.db.remove_spread(sym)

    def scan_for_entries(self):
        active = self.db.get_active_spreads()
        if len(active) >= config.MAX_OPEN_POSITIONS:
            return

        if self.market_circuit_breaker_tripped():
            return

        active_symbols = {p["symbol"] for p in active}
        active_sectors = {p["sector"] for p in active}
        quotes = self.tradier.get_quotes(config.ALL_TICKERS)

        for sym in config.ALL_TICKERS:
            if len(self.db.get_active_spreads()) >= config.MAX_OPEN_POSITIONS:
                break
            sector = config.TICKER_TO_SECTOR[sym]
            if sym in active_symbols or sector in active_sectors:
                continue

            q = quotes.get(sym, {})
            spot = float(q.get("last", 0.0))
            if spot <= 0:
                continue

            df = self.tradier.get_history(sym, days=380)
            if len(df) < 200:
                continue

            # Regime Filter: Only buy dips on stocks still in a long-term structural uptrend (> 200-day SMA)
            sma_200 = float(df["close"].rolling(200).mean().iloc[-1])
            if spot < sma_200:
                continue

            rsi = compute_rsi(df["close"], config.RSI_PERIOD)
            if rsi > config.RSI_OVERSOLD_THRESHOLD:
                continue

            log.info(f"{sym} ({sector}): Oversold signal! Spot=${spot:.2f} (> SMA200 ${sma_200:.2f}), RSI={rsi:.1f}")

            # Select optimal 30-45 DTE Bull Put Spread & check IV Rank
            candidate = self.select_bull_put_spread(sym, spot, df)
            if not candidate:
                continue

            # AI News Sanity Check (Cached per day)
            veto, reason = self.ai_filter.should_veto(sym)
            if veto:
                log.info(f"{sym}: AI VETOED trade — {reason}")
                continue

            log.info(f"{sym}: AI CLEARED ({reason}) | IVR={candidate['ivr']:.1f} | Attempting fill...")
            fill_credit = self.walk_and_fill_spread(candidate)

            if fill_credit:
                # Immediately submit GTC 50% Profit-Target closing order
                tp_debit = round(fill_credit * (1.0 - config.TAKE_PROFIT_PCT), 2)
                tp_order_id = self.tradier.place_multileg_order(
                    underlying=sym,
                    order_type="debit",
                    duration="gtc",
                    limit_price=tp_debit,
                    leg0_symbol=candidate["short_put"]["symbol"],
                    leg0_side="buy_to_close",
                    leg1_symbol=candidate["long_put"]["symbol"],
                    leg1_side="sell_to_close",
                    quantity=1,
                    tag="take_profit_50pct"
                )
                self.db.add_spread({
                    "symbol": sym,
                    "sector": sector,
                    "expiration": candidate["expiration"],
                    "short_symbol": candidate["short_put"]["symbol"],
                    "long_symbol": candidate["long_put"]["symbol"],
                    "quantity": 1,
                    "entry_credit": fill_credit,
                    "tp_order_id": tp_order_id,
                    "opened_at": datetime.now(ET).isoformat()
                })
                active_symbols.add(sym)
                active_sectors.add(sector)
                log.info(f"{sym}: GTC 50% Take-Profit placed (Order {tp_order_id}) @ ${tp_debit:.2f} debit.")

    def run(self):
        log.info("Starting BullPutBot loop...")
        while True:
            try:
                if self.check_kill_switch():
                    break

                now_et = datetime.now(ET)
                current_t = now_et.time()

                # Skip weekends
                if now_et.weekday() >= 5:
                    time.sleep(300)
                    continue

                if config.EXIT_START_TIME <= current_t <= config.EXIT_END_TIME:
                    if self.tradier.get_market_state() == "open":
                        self.manage_exits()
                        if config.ENTRY_START_TIME <= current_t <= config.ENTRY_END_TIME:
                            self.scan_for_entries()

                time.sleep(config.SCAN_INTERVAL_SECONDS)

            except Exception as e:
                log.exception(f"Unexpected error in main loop: {e}")
                time.sleep(30)


if __name__ == "__main__":
    BullPutBot().run()