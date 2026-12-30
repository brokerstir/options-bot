# bot.py
import os
import re
import csv
import json
import math
import time
import sqlite3
import logging
from datetime import datetime, date, timedelta
import pytz
import requests
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("bot.log"), logging.StreamHandler()]
)
log = logging.getLogger("BullPutBot")

ET = pytz.timezone("America/New_York")
JOURNAL_FILE = "trade_journal.csv"


def safe_float(val, default: float = 0.0) -> float:
    try:
        return float(val) if val is not None else default
    except (ValueError, TypeError):
        return default


def today_et() -> date:
    """Current trading date in U.S. Eastern Time (EC2 system clock runs in UTC)."""
    return datetime.now(ET).date()


def tick_size(symbol: str) -> float:
    return 0.05 if symbol in config.NICKEL_TICK_SYMBOLS else 0.01


def walk_step(symbol: str) -> float:
    return max(config.WALK_STEP_DOLLARS, tick_size(symbol))


def round_to_tick(price: float, symbol: str, direction: str = "nearest") -> float:
    """Round a limit price to the option tick for `symbol` ($0.05 nickel names, else $0.01).

    direction: "nearest" (default), "up", or "down".
    """
    tick = tick_size(symbol)
    units = price / tick
    if direction == "up":
        units = math.ceil(units - 1e-9)
    elif direction == "down":
        units = math.floor(units + 1e-9)
    else:
        units = round(units)
    return round(units * tick, 2)


def _as_list(val) -> list:
    """Normalize Tradier API fields that return a single dict/scalar instead of a 1-element list."""
    if val is None:
        return []
    if isinstance(val, list):
        return val
    return [val]


def validate_environment_guardrails():
    """Fail fast if a sandbox liquidity or slippage tolerance could ever run outside sandbox."""
    env = os.getenv("TRADIER_ENV", config.TRADIER_ENV).strip().lower()
    if env != "sandbox" and config.MAX_SPREAD_BID_ASK > 0.25:
        raise RuntimeError(
            f"SAFETY GUARDRAIL VIOLATION: TRADIER_ENV='{env}' cannot run with "
            f"MAX_SPREAD_BID_ASK=${config.MAX_SPREAD_BID_ASK:.2f} (> $0.25)."
        )
    if env != "sandbox" and config.MAX_SLIPPAGE_FROM_MID > 0.06:
        raise RuntimeError(
            f"SAFETY GUARDRAIL VIOLATION: TRADIER_ENV='{env}' cannot run with "
            f"MAX_SLIPPAGE_FROM_MID=${config.MAX_SLIPPAGE_FROM_MID:.2f} (> $0.06)."
        )
    log.info(
        f"Environment guardrails OK: TRADIER_ENV={env}, IS_SANDBOX={config.IS_SANDBOX}, "
        f"MAX_RISK_PER_TRADE=${config.MAX_RISK_PER_TRADE:.2f}, "
        f"ENABLE_LIVE_BEAR_CALLS={getattr(config, 'ENABLE_LIVE_BEAR_CALLS', False)}, "
        f"MAX_SPREAD_BID_ASK=${config.MAX_SPREAD_BID_ASK:.2f}, "
        f"MAX_SLIPPAGE_FROM_MID=${config.MAX_SLIPPAGE_FROM_MID:.2f}"
    )


def parse_occ_strike(option_symbol: str) -> float | None:
    """Extract strike price from standard OCC 8-digit strike suffix (e.g. ...P00045000 -> 45.00)."""
    if option_symbol and len(option_symbol) >= 9 and option_symbol[-8:].isdigit():
        return round(int(option_symbol[-8:]) / 1000.0, 2)
    return None


def parse_occ_option_type(option_symbol: str) -> str:
    """Extract 'call' or 'put' from standard OCC option symbol (e.g. ...C00105000 -> 'call')."""
    if option_symbol and len(option_symbol) >= 9 and option_symbol[-8:].isdigit():
        flag = option_symbol[-9].upper()
        if flag == "C":
            return "call"
        if flag == "P":
            return "put"
    sym_up = (option_symbol or "").upper()
    if "CALL" in sym_up or "_C" in sym_up:
        return "call"
    return "put"


def _extract_candidate_legs(candidate: dict) -> tuple[str, dict, dict]:
    """Return (strategy, short_leg_dict, long_leg_dict) for either Bull Put or Bear Call candidates."""
    if candidate.get("strategy") == "BEAR_CALL" or "short_call" in candidate:
        short_leg = candidate.get("short_leg") or candidate["short_call"]
        long_leg = candidate.get("long_leg") or candidate["long_call"]
        return "BEAR_CALL", short_leg, long_leg
    short_leg = candidate.get("short_leg") or candidate["short_put"]
    long_leg = candidate.get("long_leg") or candidate["long_put"]
    return "BULL_PUT", short_leg, long_leg


# ==============================================================================
# 1. PYDANTIC SCHEMAS FOR GEMINI STRUCTURED OUTPUTS
# ==============================================================================
class MacroRiskDigest(BaseModel):
    systemic_halt: bool = Field(
        description=(
            "True ONLY if an active, unscheduled systemic crisis threatens all risk assets "
            "(bank failure/contagion, exchange-wide trading halt, emergency Fed rate cut or intervention, "
            "or sudden major geopolitical/war shock). NEVER set True for routine scheduled economic releases "
            "(PCE, CPI, NFP, FOMC, GDP), rate commentary, or normal rallies/pullbacks."
        )
    )
    stressed_sectors: list[str] = Field(
        default_factory=list,
        description=(
            "List of sector bucket names from WATCHLIST_BY_SECTOR experiencing an acute, breaking sector shock "
            "(regulatory shutdown, fraud, bankruptcy contagion, sudden embargo/sanction); "
            "empty list for routine rotation, valuation chatter, or upcoming macro calendars."
        ),
    )
    summary: str = Field(description="Concise 1-sentence macro/sector wrap.")


class NewsVetoDecision(BaseModel):
    veto: bool = Field(
        description=(
            "True ONLY to block the ETF trade due to an acute, breaking sector/ETF shock "
            "(regulatory shutdown, fraud, bankruptcy contagion, sudden embargo/sanction); "
            "False for routine rotation, valuation chatter, normal pullbacks, or upcoming macro calendars."
        )
    )
    reason: str = Field(description="Concise 1-sentence explanation.")


class TradeSanityDecision(BaseModel):
    approve: bool = Field(description="True if the spread structure and technicals are sound; False to skip.")
    reason: str = Field(description="Concise 1-sentence risk assessment.")


# ==============================================================================
# 2. LOCAL SQLITE STATE STORE & CSV JOURNAL
# ==============================================================================
class StateDB:
    def __init__(self, db_path="bot_state.db"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_tables()
        self._init_journal()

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
            CREATE TABLE IF NOT EXISTS macro_news_cache (
                cache_bucket TEXT PRIMARY KEY,
                systemic_halt INTEGER DEFAULT 0,
                vetoed_sectors_json TEXT,
                macro_summary TEXT,
                created_at TEXT
            )
        """)
        cur.execute("PRAGMA table_info(macro_news_cache)")
        mc_cols = {row[1] for row in cur.fetchall()}
        if "systemic_halt" not in mc_cols:
            cur.execute("ALTER TABLE macro_news_cache ADD COLUMN systemic_halt INTEGER DEFAULT 0")
        cur.execute("PRAGMA table_info(setup_rejections)")
        sr_cols = {row[1] for row in cur.fetchall()}
        if sr_cols and "short_strike" not in sr_cols:
            cur.execute("DROP TABLE setup_rejections")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS setup_rejections (
                trade_date TEXT,
                symbol TEXT,
                short_strike REAL,
                reason TEXT,
                PRIMARY KEY (trade_date, symbol, short_strike)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS bot_flags (
                key TEXT PRIMARY KEY,
                value TEXT,
                updated_at TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS active_spreads (
                symbol TEXT PRIMARY KEY,
                sector TEXT,
                expiration TEXT,
                short_symbol TEXT,
                long_symbol TEXT,
                spread_width REAL,
                spread_type TEXT DEFAULT 'BULL_PUT',
                quantity INTEGER,
                entry_credit REAL,
                tp_order_id TEXT,
                opened_at TEXT,
                entry_rsi REAL,
                entry_ivr REAL,
                ai_notes TEXT
            )
        """)
        cur.execute("PRAGMA table_info(active_spreads)")
        as_cols = {row[1] for row in cur.fetchall()}
        if "spread_width" not in as_cols:
            cur.execute("ALTER TABLE active_spreads ADD COLUMN spread_width REAL")
        if "spread_type" not in as_cols:
            cur.execute("ALTER TABLE active_spreads ADD COLUMN spread_type TEXT DEFAULT 'BULL_PUT'")
        self.conn.commit()

    def _init_journal(self):
        if not os.path.exists(JOURNAL_FILE):
            with open(JOURNAL_FILE, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp_et", "event", "symbol", "sector", "expiration",
                    "short_symbol", "long_symbol", "rsi", "ivr",
                    "entry_credit", "exit_debit", "realized_pnl_dollars", "notes"
                ])

    def log_journal(
        self, event: str, symbol: str, sector: str = "", expiration: str = "",
        short_symbol: str = "", long_symbol: str = "", rsi: float = 0.0,
        ivr: float = 0.0, entry_credit: float = 0.0, exit_debit: float = 0.0,
        realized_pnl: float = 0.0, notes: str = ""
    ):
        with open(JOURNAL_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S"),
                event, symbol, sector, expiration, short_symbol, long_symbol,
                f"{rsi:.1f}", f"{ivr:.1f}", f"{entry_credit:.2f}",
                f"{exit_debit:.2f}", f"{realized_pnl:.2f}", notes
            ])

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

    @staticmethod
    def current_macro_bucket() -> str:
        now_et = datetime.now(ET)
        today_et_str = now_et.strftime("%Y-%m-%d")
        minutes_since_midnight = now_et.hour * 60 + now_et.minute
        ttl = max(1, int(config.MACRO_CACHE_TTL_MINUTES))
        slot_index = minutes_since_midnight // ttl
        return f"{today_et_str}_{slot_index}"

    def get_macro_cache(self, cache_bucket: str) -> tuple[bool, list[str], str] | None:
        cur = self.conn.cursor()
        cur.execute(
            "SELECT systemic_halt, vetoed_sectors_json, macro_summary FROM macro_news_cache WHERE cache_bucket=?",
            (cache_bucket,)
        )
        row = cur.fetchone()
        if not row:
            return None
        try:
            sectors = json.loads(row[1]) if row[1] else []
        except (TypeError, ValueError):
            sectors = []
        return bool(row[0]), sectors, row[2] or ""

    def save_macro_cache(self, cache_bucket: str, systemic_halt: bool, stressed_sectors: list[str], summary: str):
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO macro_news_cache
            (cache_bucket, systemic_halt, vetoed_sectors_json, macro_summary, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                cache_bucket,
                int(bool(systemic_halt)),
                json.dumps(list(stressed_sectors)),
                summary,
                datetime.now(ET).isoformat(),
            ),
        )
        self.conn.commit()

    def get_macro_error_cooldown(self) -> tuple[bool, list[str], str] | None:
        """Returns active fail-closed cooldown entry if within MACRO_ERROR_COOLDOWN_MINUTES."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT systemic_halt, vetoed_sectors_json, macro_summary, created_at "
            "FROM macro_news_cache WHERE cache_bucket='__ERROR_COOLDOWN__'"
        )
        row = cur.fetchone()
        if not row or not row[3]:
            return None
        try:
            created_dt = datetime.fromisoformat(row[3])
            if created_dt.tzinfo is None:
                created_dt = ET.localize(created_dt)
            age_seconds = (datetime.now(ET) - created_dt).total_seconds()
            if age_seconds < config.MACRO_ERROR_COOLDOWN_MINUTES * 60:
                return bool(row[0]), [], row[2] or ""
        except (TypeError, ValueError):
            return None
        return None

    def save_macro_error_cooldown(self, summary: str, systemic_halt: bool = True):
        self.save_macro_cache("__ERROR_COOLDOWN__", systemic_halt, [], summary)

    def count_entries_today(self) -> int:
        """Counts OPEN entries today across StateDB active_spreads and trade_journal.csv."""
        today_str = today_et().strftime("%Y-%m-%d")
        cur = self.conn.cursor()
        cur.execute(
            "SELECT COUNT(*) FROM active_spreads WHERE opened_at LIKE ?",
            (f"{today_str}%",),
        )
        db_count = int((cur.fetchone() or [0])[0])

        journal_count = 0
        if os.path.exists(JOURNAL_FILE):
            try:
                with open(JOURNAL_FILE, "r", newline="") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        ts = (row.get("timestamp_et") or "").strip()
                        ev = (row.get("event") or "").strip()
                        if ts.startswith(today_str) and ev == "OPEN":
                            journal_count += 1
            except Exception as e:
                log.warning(f"Could not read {JOURNAL_FILE} for daily entry count: {e}")
        return max(db_count, journal_count)

    def get_cached_setup_rejection(self, symbol: str, short_strike: float):
        today = datetime.now(ET).strftime("%Y-%m-%d")
        strike_key = round(float(short_strike), 2)
        cur = self.conn.cursor()
        cur.execute(
            "SELECT reason FROM setup_rejections WHERE trade_date=? AND symbol=? AND short_strike=?",
            (today, symbol, strike_key)
        )
        row = cur.fetchone()
        return row[0] if row else None

    def save_setup_rejection(self, symbol: str, short_strike: float, reason: str):
        today = datetime.now(ET).strftime("%Y-%m-%d")
        strike_key = round(float(short_strike), 2)
        cur = self.conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO setup_rejections (trade_date, symbol, short_strike, reason) VALUES (?, ?, ?, ?)",
            (today, symbol, strike_key, reason)
        )
        self.conn.commit()

    def is_halted(self) -> bool:
        cur = self.conn.cursor()
        cur.execute("SELECT value FROM bot_flags WHERE key='halted'")
        row = cur.fetchone()
        return bool(row and row[0] == "1")

    def set_halted(self, halted: bool = True):
        cur = self.conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO bot_flags VALUES ('halted', ?, ?)",
            ("1" if halted else "0", datetime.now(ET).isoformat())
        )
        self.conn.commit()

    def update_tp_order(self, symbol: str, tp_order_id: str):
        cur = self.conn.cursor()
        cur.execute("UPDATE active_spreads SET tp_order_id=? WHERE symbol=?", (tp_order_id, symbol))
        self.conn.commit()

    def get_active_spreads(self) -> list[dict]:
        cur = self.conn.cursor()
        cur.execute("SELECT * FROM active_spreads")
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def add_spread(self, data: dict):
        row = dict(data)
        if not row.get("spread_type"):
            opt_type = parse_occ_option_type(row.get("short_symbol", ""))
            row["spread_type"] = "BEAR_CALL" if opt_type == "call" else "BULL_PUT"
        cur = self.conn.cursor()
        cur.execute("""
            INSERT OR REPLACE INTO active_spreads
            (symbol, sector, expiration, short_symbol, long_symbol, spread_width, spread_type, quantity,
             entry_credit, tp_order_id, opened_at, entry_rsi, entry_ivr, ai_notes)
            VALUES (:symbol, :sector, :expiration, :short_symbol, :long_symbol, :spread_width, :spread_type, :quantity,
                    :entry_credit, :tp_order_id, :opened_at, :entry_rsi, :entry_ivr, :ai_notes)
        """, row)
        self.conn.commit()

    def remove_spread(self, symbol: str):
        cur = self.conn.cursor()
        cur.execute("DELETE FROM active_spreads WHERE symbol=?", (symbol,))
        self.conn.commit()


# ==============================================================================
# 3. TRADIER REST API CLIENT
# ==============================================================================
class TradierClient:
    def __init__(self):
        env = os.getenv("TRADIER_ENV", config.TRADIER_ENV).strip().lower()
        self.env = env
        self.base_url = (
            "https://sandbox.tradier.com/v1"
            if env == "sandbox"
            else "https://api.tradier.com/v1"
        )
        self.account_id = os.getenv("TRADIER_ACCOUNT_ID")
        access_token = os.getenv("TRADIER_ACCESS_TOKEN")
        self.headers = {
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json"
        }
        # Optional hybrid market data (read-only GET /markets/* only); account/order endpoints stay on base_url
        data_base = (os.getenv("TRADIER_DATA_BASE_URL") or "").strip().rstrip("/")
        self.data_base_url = data_base if data_base else self.base_url
        data_token = (os.getenv("TRADIER_DATA_TOKEN") or "").strip() or access_token
        self.data_headers = {
            "Authorization": f"Bearer {data_token}",
            "Accept": "application/json"
        }
        self.hybrid_data_enabled = (
            self.data_base_url != self.base_url or data_token != access_token
        )
        log.info(
            f"Initialized TradierClient in {env.upper()} mode "
            f"(account={self.base_url}, market_data={self.data_base_url}, hybrid={self.hybrid_data_enabled})"
        )

    def _raise_for_status(self, resp: requests.Response, method: str, path: str):
        status = getattr(resp, "status_code", None)
        logged = False
        if isinstance(status, int) and not (200 <= status < 300):
            body = (getattr(resp, "text", "") or "").strip()
            log.error(f"Tradier API {method} {path} failed with HTTP {status}: {body[:1000]}")
            logged = True
        try:
            resp.raise_for_status()
        except requests.HTTPError:
            if not logged:
                body = (getattr(resp, "text", "") or "").strip()
                log.error(f"Tradier API {method} {path} failed with HTTP {status}: {body[:1000]}")
            raise

    @staticmethod
    def _sanitize_order_tag(tag: str | None) -> str:
        """Tradier rejects underscores and special characters in `tag`; keep alphanumeric/hyphens only."""
        if not tag:
            return ""
        cleaned = re.sub(r"[^A-Za-z0-9-]+", "-", str(tag)).strip("-")
        return cleaned[:32]

    def _get(self, path: str, params: dict = None) -> dict:
        if path.startswith("/markets/"):
            base_url, headers = self.data_base_url, self.data_headers
        else:
            base_url, headers = self.base_url, self.headers
        resp = requests.get(f"{base_url}{path}", headers=headers, params=params, timeout=15)
        self._raise_for_status(resp, "GET", path)
        return resp.json()

    def _post(self, path: str, data: dict) -> dict:
        resp = requests.post(f"{self.base_url}{path}", headers=self.headers, data=data, timeout=15)
        self._raise_for_status(resp, "POST", path)
        return resp.json()

    def _put(self, path: str, data: dict) -> dict:
        resp = requests.put(f"{self.base_url}{path}", headers=self.headers, data=data, timeout=15)
        self._raise_for_status(resp, "PUT", path)
        return resp.json()

    def _delete(self, path: str) -> dict:
        resp = requests.delete(f"{self.base_url}{path}", headers=self.headers, timeout=15)
        self._raise_for_status(resp, "DELETE", path)
        return resp.json()

    def get_market_state(self) -> str:
        data = self._get("/markets/clock")
        return data.get("clock", {}).get("state", "closed")

    def get_account_equity(self) -> float:
        data = self._get(f"/accounts/{self.account_id}/balances")
        balances = data.get("balances", {})
        return safe_float(balances.get("total_equity"), 0.0)

    def get_quotes(self, symbols: list[str]) -> dict:
        data = self._get("/markets/quotes", {"symbols": ",".join(symbols), "greeks": "false"})
        quotes_container = data.get("quotes") or {}
        quotes = _as_list(quotes_container.get("quote"))
        return {q["symbol"]: q for q in quotes if isinstance(q, dict) and "symbol" in q}

    def get_history(self, symbol: str, days: int = 380) -> pd.DataFrame:
        start = (today_et() - timedelta(days=days)).strftime("%Y-%m-%d")
        data = self._get("/markets/history", {"symbol": symbol, "interval": "daily", "start": start})
        day_list = data.get("history") or {}
        days_data = _as_list(day_list.get("day"))
        if not days_data:
            return pd.DataFrame()
        df = pd.DataFrame(days_data)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df.dropna().reset_index(drop=True)

    def get_expirations(self, symbol: str) -> list[str]:
        data = self._get("/markets/options/expirations", {"symbol": symbol, "includeAllRoots": "true"})
        exp = data.get("expirations") or {}
        if "date" in exp:
            return _as_list(exp.get("date"))
        if "expiration" in exp:
            return _as_list(exp.get("expiration"))
        return []

    def get_option_chain(self, symbol: str, expiration: str) -> list[dict]:
        data = self._get(
            "/markets/options/chains",
            {"symbol": symbol, "expiration": expiration, "greeks": "true"}
        )
        options = data.get("options") or {}
        return _as_list(options.get("option"))

    def get_order_status(self, order_id: str) -> dict:
        data = self._get(f"/accounts/{self.account_id}/orders/{order_id}")
        return data.get("order") or {}

    def place_multileg_order(
        self,
        underlying: str,
        order_type: str,
        duration: str,
        limit_price: float,
        leg0_symbol: str,
        leg0_side: str,
        leg1_symbol: str,
        leg1_side: str,
        quantity: int = 1,
        tag: str = "bullputbot"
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
        }
        clean_tag = self._sanitize_order_tag(tag)
        if clean_tag:
            payload["tag"] = clean_tag
        res = self._post(f"/accounts/{self.account_id}/orders", payload)
        if res.get("errors") and not (res.get("order") or {}).get("id"):
            log.error(f"{underlying}: Tradier multileg order rejected with errors: {res.get('errors')}")
        return str((res.get("order") or {}).get("id", ""))

    def modify_order_price(self, order_id: str, order_type: str, duration: str, new_price: float):
        self._put(
            f"/accounts/{self.account_id}/orders/{order_id}",
            {"type": order_type, "duration": duration, "price": f"{new_price:.2f}"}
        )

    def cancel_order(self, order_id: str):
        self._delete(f"/accounts/{self.account_id}/orders/{order_id}")


# ==============================================================================
# 4. QUANTITATIVE INDICATORS & GEMINI AI RISK ANALYST
# ==============================================================================
def compute_rsi(closes: pd.Series, period: int = 14) -> float:
    delta = closes.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    last_gain = float(gain.iloc[-1])
    last_loss = float(loss.iloc[-1])
    if math.isnan(last_gain) or math.isnan(last_loss):
        return 50.0
    if last_loss == 0.0:
        return 100.0 if last_gain > 0.0 else 50.0
    rs = last_gain / last_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return float(tr.rolling(period).mean().iloc[-1])


def compute_iv_rank(df: pd.DataFrame, current_atm_iv: float) -> float:
    """Computes 252-day HV percentile (0-100) for current_atm_iv.

    Using percentile instead of min/max range prevents a single brief 20-day
    realized-volatility spike from depressing IVR for an entire year.
    Fails closed (returns 0.0) when history is insufficient or flat.
    """
    log_ret = np.log(df["close"] / df["close"].shift(1))
    rolling_hv = log_ret.rolling(20).std() * np.sqrt(252)
    hv_valid = rolling_hv.dropna().tail(252)
    if hv_valid.empty or current_atm_iv <= 0:
        return 0.0
    hv_min, hv_max = float(hv_valid.min()), float(hv_valid.max())
    if hv_max <= hv_min:
        return 0.0
    ivr = float((hv_valid <= current_atm_iv).mean() * 100.0)
    return float(np.clip(ivr, 0.0, 100.0))


class GeminiRiskAnalyst:
    def __init__(self, db: StateDB):
        self.db = db
        self.news_key = os.getenv("FREENEWS_API_KEY")
        self.gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.model = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
        log.info(f"Initialized GeminiRiskAnalyst with model '{self.model}'")

    def _query_freenews(self, query_term: str, label: str, limit: int = 8) -> tuple[bool, list[tuple[str, str]], str]:
        """Queries FreeNewsAPI `in_title` and returns (ok, [(title, formatted_line), ...], status_note)."""
        if not self.news_key:
            return False, [], "FREENEWS_API_KEY missing in .env"

        url = "https://api.freenewsapi.io/v1/news"
        headers = {"x-api-key": self.news_key}
        params = {
            "in_title": query_term,
            "language": "en",
            "country": "us",
            "limit": limit,
        }
        try:
            r = requests.get(url, headers=headers, params=params, timeout=10)
            rem_min = r.headers.get("X-RateLimit-Remaining-Minute", "?")
            rem_mo = r.headers.get("X-RateLimit-Remaining-Month", "?")

            if r.status_code == 429:
                msg = f"FREENEWS RATE LIMIT HIT (429) for {label} ('{query_term}') | MinRem={rem_min}, MonthRem={rem_mo}"
                log.error(msg)
                return False, [], msg

            if r.status_code >= 400:
                msg = f"FreeNewsAPI HTTP {r.status_code} for {label} ('{query_term}'): {r.text[:160]}"
                log.error(msg)
                return False, [], msg

            log.info(f"FreeNewsAPI quota check ({label} -> '{query_term}'): {rem_min}/min remaining, {rem_mo}/month remaining")
            if rem_mo != "?" and int(rem_mo) <= 25:
                log.warning(f"LOW FREENEWS MONTHLY QUOTA WARNING: Only {rem_mo} requests left this month!")

            payload = r.json()
            articles = payload.get("data") or payload.get("articles") or []
            items: list[tuple[str, str]] = []
            for a in articles[:limit]:
                title = (a.get("title") or "").strip()
                desc = (a.get("subtitle") or a.get("description") or "").strip()
                pub_date = (
                    a.get("published_at")
                    or a.get("publishedAt")
                    or a.get("pubDate")
                    or a.get("date")
                    or ""
                )
                pub_date = str(pub_date).strip()
                date_prefix = f"[{pub_date[:16]}] " if pub_date else ""
                if title:
                    line = f"- {date_prefix}{title}: {desc}".strip() if desc else f"- {date_prefix}{title}"
                    items.append((title, line))
            return True, items, "OK"
        except Exception as e:
            msg = f"FreeNewsAPI connection error for {label} ('{query_term}'): {e}"
            log.error(msg)
            return False, [], msg

    def _fetch_recent_headlines(self, symbol: str) -> tuple[bool, list[str], str]:
        """Returns (fetch_succeeded, headlines, status_note) so rate limits never fail open."""
        query_term = config.TICKER_NEWS_QUERY.get(symbol, symbol)
        ok, items, status_note = self._query_freenews(query_term, label=symbol, limit=8)
        return ok, [line for _, line in items], status_note

    def get_macro_risk_digest(self) -> MacroRiskDigest:
        """Tier-1 shared macro/sector digest cached per MACRO_CACHE_TTL_MINUTES bucket in SQLite."""
        bucket = self.db.current_macro_bucket()
        cached = self.db.get_macro_cache(bucket)
        if cached is not None:
            sys_halt, stressed, summary = cached
            return MacroRiskDigest(systemic_halt=sys_halt, stressed_sectors=stressed, summary=summary)

        cooldown = self.db.get_macro_error_cooldown()
        if cooldown is not None:
            sys_halt, stressed, summary = cooldown
            if not config.IS_SANDBOX:
                sys_halt = True
            return MacroRiskDigest(
                systemic_halt=sys_halt,
                stressed_sectors=stressed,
                summary=f"(cooldown) {summary}",
            )

        seen_titles: set[str] = set()
        combined_headlines: list[str] = []
        for idx, q_term in enumerate(config.MACRO_NEWS_QUERIES):
            if idx > 0:
                time.sleep(0.4)
            ok, items, status_note = self._query_freenews(q_term, label=f"MACRO:{q_term}", limit=8)
            if not ok:
                if config.IS_SANDBOX:
                    # Sandbox fails open on FreeNewsAPI 429/errors with cooldown to avoid hammering API
                    neutral_summary = f"Sandbox fail-open neutral digest ({status_note})"
                    log.warning(f"Macro digest sandbox fail-open: {neutral_summary}")
                    self.db.save_macro_error_cooldown(neutral_summary, systemic_halt=False)
                    return MacroRiskDigest(
                        systemic_halt=False,
                        stressed_sectors=[],
                        summary=neutral_summary,
                    )
                # Production remains strictly FAIL-CLOSED with cooldown so consecutive 3-min scans don't burn quota
                fail_summary = f"Fail-closed ({status_note})"
                self.db.save_macro_error_cooldown(fail_summary, systemic_halt=True)
                return MacroRiskDigest(
                    systemic_halt=True,
                    stressed_sectors=[],
                    summary=fail_summary,
                )
            for title, line in items:
                norm_title = title.lower()
                if norm_title not in seen_titles:
                    seen_titles.add(norm_title)
                    combined_headlines.append(line)

        if not combined_headlines:
            summary = "No adverse macro headlines returned in recent feed."
            self.db.save_macro_cache(bucket, False, [], summary)
            log.info(f"Macro digest updated: systemic_halt=False, stressed_sectors=[], summary={summary}")
            return MacroRiskDigest(systemic_halt=False, stressed_sectors=[], summary=summary)

        valid_buckets = list(config.WATCHLIST_BY_SECTOR.keys())
        sector_map_lines = [
            f"  - {b_name}: {', '.join(tickers)}"
            for b_name, tickers in config.WATCHLIST_BY_SECTOR.items()
        ]
        now_et_str = datetime.now(ET).strftime("%Y-%m-%d %H:%M %Z")
        today_str = today_et().isoformat()
        prompt = (
            f"Current Date/Time (U.S. Eastern): {today_str} ({now_et_str})\n\n"
            "You are the macro & sector risk gatekeeper for an automated options bot selling 30-45 DTE "
            "Bull Put Credit Spreads on liquid U.S. ETFs after technical pullbacks in uptrends (Spot > 200-day SMA).\n\n"
            "Valid sector bucket names and their ETFs:\n"
            + "\n".join(sector_map_lines)
            + "\n\nRecent macro & market headlines:\n"
            + "\n".join(combined_headlines)
            + "\n\nInstructions:\n"
            "1. Set systemic_halt=true STRICTLY for active, unscheduled systemic crises threatening all risk assets "
            "(bank failure/contagion, exchange-wide trading halt, emergency Fed rate cut or intervention, "
            "sudden major geopolitical/war shock). NEVER set systemic_halt=true for routine scheduled economic "
            "releases (PCE, CPI, NFP, FOMC, GDP), rate commentary, normal rallies/pullbacks, or stale/retrospective wraps.\n"
            f"2. Populate stressed_sectors using ONLY exact bucket names from {valid_buckets} experiencing an acute, "
            "breaking sector shock today (regulatory shutdown, fraud, bankruptcy contagion, sudden embargo/sanction). "
            "Leave stressed_sectors empty ([]) for routine rotation, valuation chatter, or upcoming macro calendars.\n"
            "3. Provide a concise 1-sentence macro/sector wrap in summary."
        )
        try:
            resp = self.gemini.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=MacroRiskDigest,
                ),
            )
            decision = MacroRiskDigest.model_validate_json(resp.text)
            clean_sectors = list(
                dict.fromkeys(s for s in decision.stressed_sectors if s in config.WATCHLIST_BY_SECTOR)
            )
            self.db.save_macro_cache(bucket, decision.systemic_halt, clean_sectors, decision.summary)
            log.info(
                f"Macro digest updated: systemic_halt={decision.systemic_halt}, "
                f"stressed_sectors={clean_sectors}, summary={decision.summary}"
            )
            return MacroRiskDigest(
                systemic_halt=decision.systemic_halt,
                stressed_sectors=clean_sectors,
                summary=decision.summary,
            )
        except Exception as e:
            log.error(f"Gemini Macro Digest API error: {e}")
            fail_summary = f"Fail-closed due to Gemini API error: {e}"
            self.db.save_macro_error_cooldown(fail_summary, systemic_halt=True)
            return MacroRiskDigest(
                systemic_halt=True,
                stressed_sectors=[],
                summary=fail_summary,
            )

    def should_veto_news(self, symbol: str, sector: str, strategy: str = "BULL_PUT") -> tuple[bool, str]:
        # Tier 1: Shared Macro & Sector Report Check
        digest = self.get_macro_risk_digest()
        if digest.systemic_halt:
            return True, f"Macro halt: {digest.summary}"

        if sector in digest.stressed_sectors:
            # Tier-1 macro cache already governs this 45-minute window; do not persist a full-day veto in ai_vetoes.
            reason = f"Sector stress ({sector}): {digest.summary}"
            return True, reason

        # Tier 2: Targeted ETF Industry-Keyword Check
        cached = self.db.get_cached_veto(symbol)
        if cached is not None:
            return cached

        query_term = config.TICKER_NEWS_QUERY.get(symbol, symbol)
        ok, headlines, status_note = self._fetch_recent_headlines(symbol)
        if not ok:
            if config.IS_SANDBOX:
                msg = f"Sandbox fail-open neutral ({status_note})"
                log.warning(f"{symbol}: Tier-2 news sandbox fail-open: {msg}")
                return False, msg
            # Production FAIL-CLOSED: Do NOT cache API/rate-limit errors for the whole day; block this attempt safely
            return True, f"Fail-closed: {status_note}"

        if not headlines:
            msg = f"No adverse headlines returned for '{query_term}'."
            self.db.save_veto(symbol, False, msg)
            return False, msg

        now_et_str = datetime.now(ET).strftime("%Y-%m-%d %H:%M %Z")
        today_str = today_et().isoformat()
        is_bear_call = (strategy == "BEAR_CALL")
        spread_desc = (
            f"30-45 DTE Bear Call Credit Spread on {symbol} (Sector Bucket: {sector}, Search Theme: '{query_term}') "
            f"after an overbought bounce in a primary downtrend (Spot < 200-day SMA)"
            if is_bear_call
            else f"30-45 DTE Bull Put Credit Spread on {symbol} (Sector Bucket: {sector}, Search Theme: '{query_term}') "
                 f"after a pullback in a primary uptrend (Spot > 200-day SMA)"
        )
        prompt = (
            f"Current Date/Time (U.S. Eastern): {today_str} ({now_et_str})\n\n"
            f"You are an institutional ETF & sector shock filter for an automated options bot considering selling a "
            f"{spread_desc}.\n\n"
            f"Review these recent '{query_term}' headlines:\n" + "\n".join(headlines) + "\n\n"
            f"Because {symbol} is a diversified ETF rather than a single company, do NOT veto for isolated "
            f"single-stock earnings, individual executive changes, routine sector rotation, valuation chatter, "
            f"normal pullbacks/rallies, stale/retrospective articles, or upcoming scheduled macro calendars "
            f"(PCE, CPI, NFP, FOMC, GDP).\n"
            f"Set veto=true ONLY if {symbol} faces an acute, breaking sector/ETF shock right now: "
            f"regulatory shutdown, fraud, bankruptcy contagion, or sudden embargo/sanction.\n"
            f"Set veto=false otherwise."
        )
        try:
            resp = self.gemini.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=NewsVetoDecision,
                ),
            )
            decision = NewsVetoDecision.model_validate_json(resp.text)
            self.db.save_veto(symbol, decision.veto, decision.reason)
            return decision.veto, decision.reason
        except Exception as e:
            log.error(f"Gemini News Veto API error for {symbol}: {e}")
            return True, f"Fail-closed due to Gemini API error: {e}"

    def review_trade_setup(self, candidate: dict, spot: float, sma_200: float, rsi: float) -> tuple[bool, str]:
        strategy, short_leg, long_leg = _extract_candidate_legs(candidate)
        is_bear_call = (strategy == "BEAR_CALL")
        short_strike = safe_float(short_leg["strike"])
        cached_reason = self.db.get_cached_setup_rejection(candidate["symbol"], short_strike)
        if cached_reason is not None:
            return False, f"(cached) {cached_reason}"

        long_strike = safe_float(long_leg["strike"])
        actual_width = safe_float(candidate.get("spread_width"), round(abs(short_strike - long_strike), 2))
        cushion_pct = (
            ((short_strike - spot) / spot) * 100.0
            if is_bear_call
            else ((spot - short_strike) / spot) * 100.0
        )
        max_loss = (actual_width - candidate["mid_credit"]) * 100.0
        ror = (candidate["mid_credit"] * 100.0) / max_loss if max_loss > 0 else 0.0
        min_credit_pct = config.MIN_CREDIT_PCT_OF_WIDTH
        min_ror = min_credit_pct / (1.0 - min_credit_pct) if min_credit_pct < 1.0 else 0.0
        short_delta = (short_leg.get("greeks") or {}).get("delta")

        if is_bear_call:
            prompt = (
                f"Review this proposed 30-45 DTE Bear Call Credit Spread on {candidate['symbol']}:\n"
                f"- Current Stock Price: ${spot:.2f} (200-day SMA: ${sma_200:.2f})\n"
                f"- 14-day RSI: {rsi:.1f} | ATM IV Percentile: {candidate['ivr']:.1f}\n"
                f"- Short Call Strike: ${short_strike:.2f} (Delta: {short_delta})\n"
                f"- Long Call Strike: ${long_strike:.2f} (Spread Width: ${actual_width:.2f}) | Expiration: {candidate['expiration']}\n"
                f"- Upside Cushion to Short Strike: {cushion_pct:.1f}%\n"
                f"- Est. Credit: ${candidate['mid_credit']:.2f} ($100x) | Max Risk: ${max_loss:.0f} | Return on Risk: {ror:.1%}\n\n"
                f"Approve (true) if the upside cushion is appropriate for the ETF's implied volatility and ~+0.25 delta "
                f"(note: low-IV ETFs such as TLT, IEF, XLF, XLV, XLP, HYG naturally have ~2%-4% cushion at +0.25 delta), "
                f"IV percentile (>= {config.MIN_IV_RANK:.0f}), and credit/risk profile "
                f"(>= {min_credit_pct:.0%} of width / >= {min_ror:.1%} return on risk) represent "
                f"a sound mean-reversion credit spread in a downtrend below the 200-day SMA. "
                f"Reject (false) only if the strike structure is clearly mispriced or risk/reward is skewed."
            )
        else:
            prompt = (
                f"Review this proposed 30-45 DTE Bull Put Credit Spread on {candidate['symbol']}:\n"
                f"- Current Stock Price: ${spot:.2f} (200-day SMA: ${sma_200:.2f})\n"
                f"- 14-day RSI: {rsi:.1f} | ATM IV Percentile: {candidate['ivr']:.1f}\n"
                f"- Short Put Strike: ${short_strike:.2f} (Delta: {short_delta})\n"
                f"- Long Put Strike: ${long_strike:.2f} (Spread Width: ${actual_width:.2f}) | Expiration: {candidate['expiration']}\n"
                f"- Downside Cushion to Short Strike: {cushion_pct:.1f}%\n"
                f"- Est. Credit: ${candidate['mid_credit']:.2f} ($100x) | Max Risk: ${max_loss:.0f} | Return on Risk: {ror:.1%}\n\n"
                f"Approve (true) if the downside cushion is appropriate for the ETF's implied volatility and ~-0.25 delta "
                f"(note: low-IV ETFs such as TLT, IEF, XLF, XLV, XLP, XLU naturally have ~2%-4% cushion at -0.25 delta), "
                f"IV percentile (>= {config.MIN_IV_RANK:.0f}), and credit/risk profile "
                f"(>= {min_credit_pct:.0%} of width / >= {min_ror:.1%} return on risk) represent "
                f"a sound mean-reversion credit spread. Reject (false) only if the strike structure is clearly mispriced or risk/reward is skewed."
            )
        try:
            resp = self.gemini.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=TradeSanityDecision,
                ),
            )
            decision = TradeSanityDecision.model_validate_json(resp.text)
            if not decision.approve:
                self.db.save_setup_rejection(candidate["symbol"], short_strike, decision.reason)
            return decision.approve, decision.reason
        except Exception as e:
            log.warning(f"Gemini Trade Review skipped due to error ({e}); proceeding on quant rules.")
            return True, "Quant rules passed (AI review bypassed on API error)."


# ==============================================================================
# 5. EXECUTION & POSITION MANAGEMENT ENGINE
# ==============================================================================
class BullPutBot:
    TERMINAL_FAIL_STATUSES = ("canceled", "rejected", "expired")

    def __init__(self):
        validate_environment_guardrails()
        self.db = StateDB()
        self.tradier = TradierClient()
        self.ai = GeminiRiskAnalyst(self.db)
        self.scan_count = 0
        self.history_cache: dict[tuple[str, str], pd.DataFrame] = {}
        self.stop_breach_counts: dict[str, int] = {}
        self.shadow_logged_today: set[tuple[str, str, float]] = set()
        self.veto_logged_keys: set[tuple[str, str, str]] = set()
        if self.db.is_halted():
            log.critical("Bot started with persistent HALTED flag set: new entries disabled, exits still managed.")

    # --------------------------------------------------------------------------
    # Risk guardrails
    # --------------------------------------------------------------------------
    def check_kill_switch(self) -> bool:
        """Returns True if new entries must be blocked. Never stops the process (avoids systemd restart loops)."""
        if self.db.is_halted():
            return True
        equity = self.tradier.get_account_equity()
        if equity <= 0:
            log.warning(f"Account equity returned ${equity:.2f}; blocking new entries this cycle (fail-closed).")
            return True
        if equity < config.KILL_SWITCH_EQUITY:
            self.db.set_halted(True)
            log.critical(
                f"KILL SWITCH TRIGGERED: Equity ${equity:.2f} < ${config.KILL_SWITCH_EQUITY:.2f}. "
                f"HALTED flag persisted — new entries disabled; existing spreads remain managed."
            )
            return True
        return False

    def get_daily_history(self, symbol: str) -> pd.DataFrame:
        """380-day daily bars fetched once per ET trading day per symbol (completed sessions only)."""
        today_str = today_et().strftime("%Y-%m-%d")
        key = (today_str, symbol)
        if key not in self.history_cache:
            # Evict prior-day entries so memory never grows across sessions
            for stale in [k for k in self.history_cache if k[0] != today_str]:
                del self.history_cache[stale]
            df = self.tradier.get_history(symbol, days=380)
            if df.empty:
                return df  # don't cache empty responses; retry on next scan
            if "date" in df.columns:
                df = df[df["date"].astype(str) < today_str].reset_index(drop=True)
            self.history_cache[key] = df
        return self.history_cache[key]

    def market_circuit_breaker_tripped(self) -> bool:
        quotes = self.tradier.get_quotes(["SPY", "QQQ"])
        for idx in ["SPY", "QQQ"]:
            q = quotes.get(idx, {})
            if not q:
                continue
            spot = safe_float(q.get("last"), 0.0)
            prev_close = safe_float(q.get("prevclose"), 0.0)
            if spot <= 0 or prev_close <= 0:
                continue
            df = self.get_daily_history(idx)
            if df.empty:
                continue
            atr = compute_atr(df, 14)
            intraday_move = spot - prev_close
            if atr > 0 and intraday_move < -(config.MARKET_ATR_MULTIPLIER * atr):
                log.warning(
                    f"Market circuit breaker tripped: {idx} dropped ${abs(intraday_move):.2f} "
                    f"(> {config.MARKET_ATR_MULTIPLIER}x ATR ${atr:.2f})"
                )
                return True
        return False

    def bear_rally_circuit_breaker_tripped(self, quotes: dict | None = None) -> bool:
        """Upside-only circuit breaker for Bear Call shadow mode (blocks short calls on >1.5x ATR rips)."""
        if quotes is None:
            quotes = self.tradier.get_quotes(["SPY", "QQQ"])
        for idx in ["SPY", "QQQ"]:
            q = quotes.get(idx, {})
            if not q:
                continue
            spot = safe_float(q.get("last"), 0.0)
            prev_close = safe_float(q.get("prevclose"), 0.0)
            if spot <= 0 or prev_close <= 0:
                continue
            df = self.get_daily_history(idx)
            if df.empty:
                continue
            atr = compute_atr(df, 14)
            intraday_move = spot - prev_close
            if atr > 0 and intraday_move > (config.MARKET_ATR_MULTIPLIER * atr):
                log.warning(
                    f"Bear Call shadow rally breaker tripped: {idx} rallied +${intraday_move:.2f} "
                    f"(> {config.MARKET_ATR_MULTIPLIER}x ATR ${atr:.2f})"
                )
                return True
        return False

    # --------------------------------------------------------------------------
    # Candidate selection
    # --------------------------------------------------------------------------
    def select_bull_put_spread(
        self,
        symbol: str,
        spot_price: float,
        df_hist: pd.DataFrame,
        sma_200: float | None = None,
        funnel: dict[str, int] | None = None,
    ):
        def _bump(gate: str):
            if funnel is not None:
                funnel[gate] = funnel.get(gate, 0) + 1

        expirations = self.tradier.get_expirations(symbol)
        today = today_et()
        valid_exps = []
        for exp_str in expirations:
            dte = (datetime.strptime(exp_str, "%Y-%m-%d").date() - today).days
            if config.TARGET_DTE_MIN <= dte <= config.TARGET_DTE_MAX:
                valid_exps.append((abs(dte - 37), exp_str))
        if not valid_exps:
            _bump("no_chain")
            log.info(
                f"{symbol}: Skipping — No expirations in {config.TARGET_DTE_MIN}-{config.TARGET_DTE_MAX} DTE window "
                f"(available: {len(expirations)})."
            )
            return None

        first_fail_gate = None
        first_fail_msg = None

        for _, target_exp in sorted(valid_exps):
            chain = self.tradier.get_option_chain(symbol, target_exp)
            puts = [o for o in chain if o.get("option_type") == "put" and o.get("greeks")]
            if not puts:
                if first_fail_gate is None:
                    first_fail_gate = "no_chain"
                    first_fail_msg = f"{symbol}: Skipping — Empty put option chain or missing greeks for {target_exp}."
                continue

            atm_put = min(puts, key=lambda x: abs(safe_float(x["strike"]) - spot_price))
            atm_iv = safe_float(atm_put["greeks"].get("mid_iv"), 0.0)
            ivr = compute_iv_rank(df_hist, atm_iv)
            if ivr < config.MIN_IV_RANK:
                if first_fail_gate is None:
                    first_fail_gate = "ivr_low"
                    first_fail_msg = (
                        f"{symbol}: Skipping — IV Rank {ivr:.1f} < {config.MIN_IV_RANK} "
                        f"(ATM IV={atm_iv:.3f}, exp={target_exp})."
                    )
                continue

            short_candidates = []
            for p in puts:
                p_strike = safe_float(p.get("strike"), 0.0)
                if config.REQUIRE_SHORT_BELOW_SMA200 and sma_200 is not None and p_strike > sma_200:
                    continue
                delta = safe_float(p["greeks"].get("delta"), 0.0)
                if abs(delta - config.TARGET_SHORT_DELTA) <= config.DELTA_TOLERANCE:
                    short_candidates.append((abs(delta - config.TARGET_SHORT_DELTA), p))
            if not short_candidates:
                if first_fail_gate is None:
                    deltas = [safe_float(p["greeks"].get("delta"), 0.0) for p in puts]
                    nearest_d = min(deltas, key=lambda d: abs(d - config.TARGET_SHORT_DELTA)) if deltas else 0.0
                    sma_note = (
                        f" with strike <= SMA200 (${sma_200:.2f})"
                        if config.REQUIRE_SHORT_BELOW_SMA200 and sma_200 is not None
                        else ""
                    )
                    first_fail_gate = "delta_miss"
                    first_fail_msg = (
                        f"{symbol}: Skipping — No short put within delta {config.TARGET_SHORT_DELTA:.2f} ± "
                        f"{config.DELTA_TOLERANCE:.2f}{sma_note} on {target_exp} (nearest delta={nearest_d:.3f})."
                    )
                continue

            for _, short_put in sorted(short_candidates, key=lambda x: x[0]):
                short_strike = safe_float(short_put["strike"])
                s_bid = safe_float(short_put.get("bid"), 0.0)
                s_ask = safe_float(short_put.get("ask"), 0.0)
                if s_bid <= 0.0 or s_ask < s_bid:
                    if first_fail_gate is None:
                        first_fail_gate = "liquidity"
                        first_fail_msg = (
                            f"{symbol}: Skipping — Invalid/zero quote on short put ${short_strike:.2f} "
                            f"(bid=${s_bid:.2f}, ask=${s_ask:.2f}) on {target_exp}."
                        )
                    continue

                long_candidates = []
                for p in puts:
                    p_strike = safe_float(p["strike"])
                    width = round(short_strike - p_strike, 2)
                    if config.SPREAD_WIDTH_MIN <= width <= config.SPREAD_WIDTH_MAX:
                        long_candidates.append((width, p))
                if not long_candidates:
                    if first_fail_gate is None:
                        first_fail_gate = "no_width"
                        first_fail_msg = (
                            f"{symbol}: Skipping — No protective long put "
                            f"${config.SPREAD_WIDTH_MIN:.2f}-${config.SPREAD_WIDTH_MAX:.2f} "
                            f"below short strike ${short_strike:.2f} on {target_exp}."
                        )
                    continue

                # Try protective strikes from widest to narrowest within [$2.00, $5.00]
                for actual_width, long_put in sorted(long_candidates, key=lambda x: x[0], reverse=True):
                    long_strike = safe_float(long_put["strike"])
                    l_bid = safe_float(long_put.get("bid"), 0.0)
                    l_ask = safe_float(long_put.get("ask"), 0.0)
                    if l_ask <= 0.0 or l_ask < l_bid:
                        if first_fail_gate is None:
                            first_fail_gate = "liquidity"
                            first_fail_msg = (
                                f"{symbol}: Skipping — Invalid/zero quote on long put ${long_strike:.2f} "
                                f"(bid=${l_bid:.2f}, ask=${l_ask:.2f}) on {target_exp}."
                            )
                        continue

                    spread_bid = s_bid - l_ask
                    spread_ask = s_ask - l_bid
                    spread_ba_width = round(spread_ask - spread_bid, 2)
                    mid_credit = round((spread_bid + spread_ask) / 2.0, 2)
                    min_credit_req = round(actual_width * config.MIN_CREDIT_PCT_OF_WIDTH, 2)
                    max_loss = round((actual_width - mid_credit) * 100.0, 2)

                    if (
                        spread_ba_width <= config.MAX_SPREAD_BID_ASK
                        and mid_credit >= min_credit_req
                        and max_loss <= config.MAX_RISK_PER_TRADE
                    ):
                        log.info(
                            f"{symbol}: Candidate selected — {target_exp} ${short_strike:.2f}/${long_strike:.2f} "
                            f"(width=${actual_width:.2f}, mid=${mid_credit:.2f}, ba=${spread_ba_width:.2f}, IVR={ivr:.1f})"
                        )
                        return {
                            "strategy": "BULL_PUT",
                            "symbol": symbol,
                            "expiration": target_exp,
                            "short_put": short_put,
                            "long_put": long_put,
                            "spread_width": actual_width,
                            "mid_credit": mid_credit,
                            "spread_ba_width": spread_ba_width,
                            "max_loss": max_loss,
                            "ivr": ivr
                        }

                    if first_fail_gate is None:
                        if spread_ba_width > config.MAX_SPREAD_BID_ASK:
                            first_fail_gate = "liquidity"
                        elif mid_credit < min_credit_req:
                            first_fail_gate = "credit_low"
                        else:
                            first_fail_gate = "risk_high"
                        first_fail_msg = (
                            f"{symbol}: Skipping — No spread across candidate expirations/strikes passed filters "
                            f"(widest ${short_strike:.2f}/${long_strike:.2f} width=${actual_width:.2f} on {target_exp}: "
                            f"ba=${spread_ba_width:.2f} (max ${config.MAX_SPREAD_BID_ASK:.2f}), "
                            f"credit=${mid_credit:.2f} (min ${min_credit_req:.2f}), "
                            f"max_loss=${max_loss:.0f} (max ${config.MAX_RISK_PER_TRADE:.0f}))."
                        )

        if first_fail_gate:
            _bump(first_fail_gate)
        if first_fail_msg:
            log.info(first_fail_msg)
        return None

    def select_bear_call_spread(
        self,
        symbol: str,
        spot_price: float,
        df_hist: pd.DataFrame,
        funnel: dict[str, int] | None = None,
    ):
        """Evaluates a 30-45 DTE Bear Call Credit Spread candidate for shadow (log-only) validation."""
        def _bump(gate: str):
            if funnel is not None:
                funnel[gate] = funnel.get(gate, 0) + 1

        expirations = self.tradier.get_expirations(symbol)
        today = today_et()
        valid_exps = []
        for exp_str in expirations:
            dte = (datetime.strptime(exp_str, "%Y-%m-%d").date() - today).days
            if config.TARGET_DTE_MIN <= dte <= config.TARGET_DTE_MAX:
                valid_exps.append((abs(dte - 37), exp_str))
        if not valid_exps:
            _bump("no_chain")
            return None

        first_fail_gate = None
        for _, target_exp in sorted(valid_exps):
            chain = self.tradier.get_option_chain(symbol, target_exp)
            calls = [o for o in chain if o.get("option_type") == "call" and o.get("greeks")]
            if not calls:
                if first_fail_gate is None:
                    first_fail_gate = "no_chain"
                continue

            atm_call = min(calls, key=lambda x: abs(safe_float(x["strike"]) - spot_price))
            atm_iv = safe_float(atm_call["greeks"].get("mid_iv"), 0.0)
            ivr = compute_iv_rank(df_hist, atm_iv)
            if ivr < config.MIN_IV_RANK:
                if first_fail_gate is None:
                    first_fail_gate = "ivr_low"
                continue

            short_candidates = []
            for c in calls:
                delta = safe_float(c["greeks"].get("delta"), 0.0)
                if abs(delta - config.BEAR_CALL_TARGET_SHORT_DELTA) <= config.DELTA_TOLERANCE:
                    short_candidates.append((abs(delta - config.BEAR_CALL_TARGET_SHORT_DELTA), c))
            if not short_candidates:
                if first_fail_gate is None:
                    first_fail_gate = "delta_miss"
                continue

            for _, short_call in sorted(short_candidates, key=lambda x: x[0]):
                short_strike = safe_float(short_call["strike"])
                s_bid = safe_float(short_call.get("bid"), 0.0)
                s_ask = safe_float(short_call.get("ask"), 0.0)
                if s_bid <= 0.0 or s_ask < s_bid:
                    if first_fail_gate is None:
                        first_fail_gate = "liquidity"
                    continue

                long_candidates = []
                for c in calls:
                    c_strike = safe_float(c["strike"])
                    width = round(c_strike - short_strike, 2)
                    if config.SPREAD_WIDTH_MIN <= width <= config.SPREAD_WIDTH_MAX:
                        long_candidates.append((width, c))
                if not long_candidates:
                    if first_fail_gate is None:
                        first_fail_gate = "no_width"
                    continue

                for actual_width, long_call in sorted(long_candidates, key=lambda x: x[0], reverse=True):
                    l_bid = safe_float(long_call.get("bid"), 0.0)
                    l_ask = safe_float(long_call.get("ask"), 0.0)
                    if l_ask <= 0.0 or l_ask < l_bid:
                        if first_fail_gate is None:
                            first_fail_gate = "liquidity"
                        continue

                    spread_bid = s_bid - l_ask
                    spread_ask = s_ask - l_bid
                    spread_ba_width = round(spread_ask - spread_bid, 2)
                    mid_credit = round((spread_bid + spread_ask) / 2.0, 2)
                    min_credit_req = round(actual_width * config.MIN_CREDIT_PCT_OF_WIDTH, 2)
                    max_loss = round((actual_width - mid_credit) * 100.0, 2)

                    if (
                        spread_ba_width <= config.MAX_SPREAD_BID_ASK
                        and mid_credit >= min_credit_req
                        and max_loss <= config.MAX_RISK_PER_TRADE
                    ):
                        return {
                            "strategy": "BEAR_CALL",
                            "symbol": symbol,
                            "expiration": target_exp,
                            "short_call": short_call,
                            "long_call": long_call,
                            "spread_width": actual_width,
                            "mid_credit": mid_credit,
                            "spread_ba_width": spread_ba_width,
                            "max_loss": max_loss,
                            "ivr": ivr,
                        }

                    if first_fail_gate is None:
                        if spread_ba_width > config.MAX_SPREAD_BID_ASK:
                            first_fail_gate = "liquidity"
                        elif mid_credit < min_credit_req:
                            first_fail_gate = "credit_low"
                        else:
                            first_fail_gate = "risk_high"

        if first_fail_gate:
            _bump(first_fail_gate)
        return None

    # --------------------------------------------------------------------------
    # Order execution helpers (race-safe walking)
    # --------------------------------------------------------------------------
    def _query_order(self, order_id: str) -> tuple[str, float]:
        """Returns (status, abs(avg_fill_price)); ('', 0.0) if the status call itself fails."""
        try:
            obj = self.tradier.get_order_status(order_id)
        except Exception as e:
            log.error(f"Order {order_id}: status query failed: {e}")
            return "", 0.0
        return obj.get("status", ""), abs(safe_float(obj.get("avg_fill_price"), 0.0))

    def _cancel_and_verify(self, sym: str, order_id: str) -> tuple[str, float]:
        """Cancels an order, then re-queries so a fill that raced the cancel is never lost."""
        try:
            self.tradier.cancel_order(order_id)
        except Exception as e:
            log.warning(f"{sym}: cancel_order({order_id}) raised {e}; re-checking status...")
        time.sleep(1)
        status, fill = self._query_order(order_id)
        if status not in ("filled",) + self.TERMINAL_FAIL_STATUSES:
            # Cancel may not have taken effect yet — try once more before giving up
            try:
                self.tradier.cancel_order(order_id)
            except Exception as e:
                log.warning(f"{sym}: second cancel_order({order_id}) raised {e}")
            time.sleep(1)
            status, fill = self._query_order(order_id)
            if status not in ("filled",) + self.TERMINAL_FAIL_STATUSES:
                log.critical(f"{sym}: Order {order_id} still '{status}' after two cancel attempts — CHECK BROKER MANUALLY.")
        return status, fill

    def _walk_limit_order(
        self, sym: str, order_id: str, order_type: str,
        start_price: float, bound_price: float, direction: int
    ) -> float | None:
        """Walks a working limit order toward `bound_price` until filled.

        direction=-1 for credits (walk price down to floor), +1 for debits (walk price up to cap).
        Returns the confirmed fill price, or None if the order ended unfilled.
        """
        step = walk_step(sym)
        current_price = start_price
        status_errors = 0

        while True:
            time.sleep(config.WALK_INTERVAL_SECONDS)
            status, fill = self._query_order(order_id)

            if status == "filled":
                fill = fill or current_price
                log.info(f"{sym}: FILLED order {order_id} @ ${fill:.2f} {order_type}")
                return fill

            if status in self.TERMINAL_FAIL_STATUSES:
                log.warning(f"{sym}: Order {order_id} ended with status '{status}'")
                return None

            if status == "":
                status_errors += 1
                if status_errors >= 6:
                    log.error(f"{sym}: Repeated status failures on {order_id}; canceling.")
                    status, fill = self._cancel_and_verify(sym, order_id)
                    return (fill or current_price) if status == "filled" else None
                continue
            status_errors = 0

            next_price = round_to_tick(current_price + direction * step, sym)
            beyond_bound = next_price < bound_price if direction < 0 else next_price > bound_price
            if beyond_bound:
                log.info(f"{sym}: Limit bound ${bound_price:.2f} reached. Canceling unfilled order {order_id}.")
                status, fill = self._cancel_and_verify(sym, order_id)
                if status == "filled":
                    fill = fill or current_price
                    log.info(f"{sym}: Order {order_id} FILLED during cancel @ ${fill:.2f} {order_type}")
                    return fill
                return None

            try:
                self.tradier.modify_order_price(order_id, order_type, "day", next_price)
                current_price = next_price
                log.info(f"{sym}: Walking {order_type} limit to ${current_price:.2f}...")
            except Exception as e:
                log.warning(f"{sym}: modify_order_price({order_id}) raised {e}; re-checking status...")
                time.sleep(1)
                status, fill = self._query_order(order_id)
                if status == "filled":
                    fill = fill or current_price
                    log.info(f"{sym}: Order {order_id} FILLED (modify raced fill) @ ${fill:.2f} {order_type}")
                    return fill
                if status in self.TERMINAL_FAIL_STATUSES:
                    log.warning(f"{sym}: Order {order_id} ended with status '{status}'")
                    return None
                # Otherwise still working at previous price — keep walking from there

    def walk_and_fill_spread(self, candidate: dict) -> float | None:
        sym = candidate["symbol"]
        strategy, short_leg, long_leg = _extract_candidate_legs(candidate)
        is_bear_call = (strategy == "BEAR_CALL")
        actual_width = safe_float(
            candidate.get("spread_width"),
            round(abs(safe_float(short_leg["strike"]) - safe_float(long_leg["strike"])), 2),
        )
        min_credit_floor = max(
            round(actual_width * config.MIN_CREDIT_PCT_OF_WIDTH, 2),
            round(actual_width - (config.MAX_RISK_PER_TRADE / 100.0), 2),
        )
        start_price = round_to_tick(candidate["mid_credit"], sym)
        min_acceptable = round_to_tick(
            max(min_credit_floor, start_price - config.MAX_SLIPPAGE_FROM_MID), sym, "up"
        )
        if start_price < min_acceptable:
            log.info(f"{sym}: Tick-rounded credit ${start_price:.2f} below minimum ${min_acceptable:.2f}; skipping.")
            return None

        order_kwargs = {
            "underlying": sym,
            "order_type": "credit",
            "duration": "day",
            "limit_price": start_price,
            "leg0_symbol": short_leg["symbol"],
            "leg0_side": "sell_to_open",
            "leg1_symbol": long_leg["symbol"],
            "leg1_side": "buy_to_open",
            "quantity": 1,
        }
        if is_bear_call:
            order_kwargs["tag"] = "bearcallbot"

        try:
            order_id = self.tradier.place_multileg_order(**order_kwargs)
        except Exception as e:
            log.error(f"{sym}: Entry order submission failed: {e}")
            return None
        if not order_id:
            return None

        spread_label = "Bear Call Spread" if is_bear_call else "Bull Put Spread"
        log.info(f"{sym}: Submitted {spread_label} order {order_id} @ ${start_price:.2f} credit")
        return self._walk_limit_order(sym, order_id, "credit", start_price, min_acceptable, direction=-1)

    def place_take_profit(self, sym: str, short_symbol: str, long_symbol: str,
                          entry_credit: float, quantity: int) -> str:
        """Places the GTC 50% take-profit. Returns order id, or '' on failure (retried by manage_exits)."""
        tp_debit = max(
            tick_size(sym),
            round_to_tick(entry_credit * (1.0 - config.TAKE_PROFIT_PCT), sym, "down")
        )
        try:
            tp_order_id = self.tradier.place_multileg_order(
                underlying=sym,
                order_type="debit",
                duration="gtc",
                limit_price=tp_debit,
                leg0_symbol=short_symbol,
                leg0_side="buy_to_close",
                leg1_symbol=long_symbol,
                leg1_side="sell_to_close",
                quantity=quantity,
                tag="takeprofit50pct"
            )
        except Exception as e:
            log.error(f"{sym}: GTC take-profit placement failed ({e}); will retry next scan.")
            return ""
        if tp_order_id:
            log.info(f"{sym}: GTC 50% Take-Profit placed (Order {tp_order_id}) @ ${tp_debit:.2f} debit.")
        return tp_order_id

    def walk_and_close_spread(self, pos: dict, close_mid: float, close_ask: float | None = None) -> float | None:
        """Closes a spread with a walking debit limit starting at mid-price and walking toward ask."""
        sym = pos["symbol"]
        actual_width = safe_float(pos.get("spread_width"), 0.0)
        if actual_width <= 0:
            s_strike = parse_occ_strike(pos.get("short_symbol", ""))
            l_strike = parse_occ_strike(pos.get("long_symbol", ""))
            if s_strike is not None and l_strike is not None and s_strike != l_strike:
                actual_width = round(abs(s_strike - l_strike), 2)
            else:
                actual_width = config.SPREAD_WIDTH_MAX
        worst_ref = max(close_mid, close_ask) if close_ask is not None else close_mid
        cap = round_to_tick(min(worst_ref + config.EXIT_MAX_CHASE, actual_width), sym, "down")
        start_price = max(tick_size(sym), min(round_to_tick(close_mid, sym, "up"), cap))
        try:
            order_id = self.tradier.place_multileg_order(
                underlying=sym,
                order_type="debit",
                duration="day",
                limit_price=start_price,
                leg0_symbol=pos["short_symbol"],
                leg0_side="buy_to_close",
                leg1_symbol=pos["long_symbol"],
                leg1_side="sell_to_close",
                quantity=pos["quantity"],
                tag="riskexit"
            )
        except Exception as e:
            log.error(f"{sym}: Exit order submission failed: {e}")
            return None
        if not order_id:
            return None

        log.info(f"{sym}: Submitted closing order {order_id} @ ${start_price:.2f} debit (cap ${cap:.2f})")
        return self._walk_limit_order(sym, order_id, "debit", start_price, cap, direction=+1)

    # --------------------------------------------------------------------------
    # Position management
    # --------------------------------------------------------------------------
    @staticmethod
    def _is_bear_call_position(pos: dict) -> bool:
        if pos.get("spread_type") == "BEAR_CALL":
            return True
        if pos.get("spread_type") == "BULL_PUT" and parse_occ_option_type(pos.get("short_symbol", "")) != "call":
            return False
        return parse_occ_option_type(pos.get("short_symbol", "")) == "call"

    def _record_take_profit(self, pos: dict, tp_id: str, fill: float):
        sym = pos["symbol"]
        exit_debit = fill or pos["entry_credit"] * (1.0 - config.TAKE_PROFIT_PCT)
        pnl = (pos["entry_credit"] - exit_debit) * 100.0 * pos["quantity"]
        spread_tag = "Bear Call" if self._is_bear_call_position(pos) else "Bull Put"
        log.info(f"{sym}: 50% Take-Profit GTC order {tp_id} FILLED ({spread_tag})! Realized P&L: +${pnl:.2f}")
        self.db.log_journal(
            "TAKE_PROFIT", sym, pos["sector"], pos["expiration"],
            pos["short_symbol"], pos["long_symbol"], pos.get("entry_rsi") or 0.0,
            pos.get("entry_ivr") or 0.0, pos["entry_credit"], exit_debit, pnl,
            f"[{spread_tag}] GTC order {tp_id} filled"
        )
        self.db.remove_spread(sym)
        self.stop_breach_counts.pop(sym, None)

    def manage_exits(self):
        active = self.db.get_active_spreads()
        if not active:
            return

        today = today_et()
        for pos in active:
            sym = pos["symbol"]
            tp_id = pos["tp_order_id"]

            if tp_id:
                tp_status, tp_fill = self._query_order(tp_id)
                if tp_status == "filled":
                    self._record_take_profit(pos, tp_id, tp_fill)
                    continue
                if tp_status in self.TERMINAL_FAIL_STATUSES:
                    log.warning(f"{sym}: TP order {tp_id} is '{tp_status}'; clearing so it can be re-placed.")
                    self.db.update_tp_order(sym, "")
                    tp_id = ""

            quotes = self.tradier.get_quotes([pos["short_symbol"], pos["long_symbol"]])
            q_short = quotes.get(pos["short_symbol"], {})
            q_long = quotes.get(pos["long_symbol"], {})
            if not q_short or not q_long:
                continue

            s_bid = safe_float(q_short.get("bid"), 0.0)
            s_ask = safe_float(q_short.get("ask"), 0.0)
            l_bid = safe_float(q_long.get("bid"), 0.0)
            l_ask = safe_float(q_long.get("ask"), 0.0)
            if s_ask <= 0.0 or (l_bid <= 0.0 and l_ask <= 0.0):
                log.warning(
                    f"{sym}: Skipping exit valuation due to stale/zero leg quotes "
                    f"(short={s_bid:.2f}/{s_ask:.2f}, long={l_bid:.2f}/{l_ask:.2f})."
                )
                continue

            is_bear_call = self._is_bear_call_position(pos)
            spread_tag = "Bear Call" if is_bear_call else "Bull Put"
            confirm_scans_req = (
                int(getattr(config, "BEAR_CALL_STOP_LOSS_CONFIRM_SCANS", 1))
                if is_bear_call
                else int(config.STOP_LOSS_CONFIRM_SCANS)
            )

            close_ask = s_ask - l_bid
            close_bid = s_bid - l_ask
            close_mid = round((close_ask + close_bid) / 2.0, 2)
            stop_trigger = pos["entry_credit"] * config.STOP_LOSS_MULTIPLE
            dte_remaining = (datetime.strptime(pos["expiration"], "%Y-%m-%d").date() - today).days

            stop_confirmed = False
            if close_mid >= stop_trigger:
                breaches = self.stop_breach_counts.get(sym, 0) + 1
                self.stop_breach_counts[sym] = breaches
                if breaches >= confirm_scans_req:
                    stop_confirmed = True
                else:
                    log.warning(
                        f"{sym} ({spread_tag}): Stop-loss breach {breaches}/{confirm_scans_req} "
                        f"(mid=${close_mid:.2f}, ask=${close_ask:.2f}, stop=${stop_trigger:.2f}); "
                        f"awaiting next scan confirmation."
                    )
            else:
                if self.stop_breach_counts.get(sym, 0) > 0:
                    log.info(
                        f"{sym} ({spread_tag}): Spread mid-price recovered (${close_mid:.2f} < stop ${stop_trigger:.2f}); "
                        f"resetting stop-loss breach counter."
                    )
                self.stop_breach_counts.pop(sym, None)

            time_stop_hit = dte_remaining <= config.TIME_STOP_DTE

            if not (stop_confirmed or time_stop_hit):
                if not tp_id:
                    new_tp = self.place_take_profit(
                        sym, pos["short_symbol"], pos["long_symbol"], pos["entry_credit"], pos["quantity"]
                    )
                    if new_tp:
                        self.db.update_tp_order(sym, new_tp)
                continue

            event_type = "STOP_LOSS" if stop_confirmed else "TIME_STOP"
            reason = (
                f"[{spread_tag}] {event_type} (mid=${close_mid:.2f}, ask=${close_ask:.2f}, "
                f"stop=${stop_trigger:.2f}, DTE={dte_remaining})"
            )
            log.warning(f"{sym}: Triggering {reason}. Canceling GTC TP {tp_id or '(none)'} and closing spread...")

            if tp_id:
                tp_status, tp_fill = self._cancel_and_verify(sym, tp_id)
                if tp_status == "filled":
                    log.info(f"{sym}: TP {tp_id} filled before cancel took effect — skipping risk exit.")
                    self._record_take_profit(pos, tp_id, tp_fill)
                    continue
                if tp_status not in self.TERMINAL_FAIL_STATUSES:
                    log.error(f"{sym}: TP {tp_id} not confirmed canceled ('{tp_status}'); retrying exit next scan.")
                    continue
                self.db.update_tp_order(sym, "")

            exit_debit = self.walk_and_close_spread(pos, close_mid, close_ask=close_ask)
            if exit_debit is None:
                log.error(f"{sym}: {event_type} exit NOT filled; position kept in state and retried next scan.")
                continue

            pnl = (pos["entry_credit"] - exit_debit) * 100.0 * pos["quantity"]
            log.warning(f"{sym}: {event_type} exit FILLED @ ${exit_debit:.2f} debit. Realized P&L: ${pnl:.2f}")
            self.db.log_journal(
                event_type, sym, pos["sector"], pos["expiration"],
                pos["short_symbol"], pos["long_symbol"], pos.get("entry_rsi") or 0.0,
                pos.get("entry_ivr") or 0.0, pos["entry_credit"], exit_debit, pnl,
                f"{reason} | filled @ ${exit_debit:.2f}"
            )
            self.db.remove_spread(sym)
            self.stop_breach_counts.pop(sym, None)

    # --------------------------------------------------------------------------
    # Entry scanning
    # --------------------------------------------------------------------------
    @staticmethod
    def format_scan_funnel(funnel: dict[str, int]) -> str:
        core_keys = [
            "below_sma200",
            "near_sma200",
            "falling_sma200",
            "rsi_high",
            "ivr_low",
            "delta_miss",
            "credit_low",
            "liquidity",
            "risk_high",
            "ai_veto",
            "filled",
        ]
        extra_keys = ["active_or_cap", "no_data", "no_chain", "no_width", "unfilled"]
        parts = [f"{k}={funnel.get(k, 0)}" for k in core_keys]
        for k in extra_keys:
            if funnel.get(k, 0) > 0:
                parts.append(f"{k}={funnel[k]}")
        return ", ".join(parts)

    @staticmethod
    def format_bear_shadow_funnel(funnel: dict[str, int]) -> str:
        core_keys = [
            "downtrend_eligible",
            "near_sma200",
            "rising_sma200",
            "rsi_low",
            "ivr_low",
            "delta_miss",
            "credit_low",
            "liquidity",
            "risk_high",
            "shadow_signals",
        ]
        extra_keys = ["live_candidates", "rally_breaker", "no_chain", "no_width", "active_or_cap"]
        parts = [f"{k}={funnel.get(k, 0)}" for k in core_keys]
        for k in extra_keys:
            if funnel.get(k, 0) > 0:
                parts.append(f"{k}={funnel[k]}")
        return ", ".join(parts)

    def _record_shadow_bear_call(
        self,
        cand: dict,
        sector: str,
        spot: float,
        sma_200: float,
        rsi: float,
        shadow_funnel: dict[str, int] | None = None,
        note_prefix: str = "SHADOW_ONLY",
    ):
        """Logs a deduplicated fallback SHADOW_BEAR_CALL entry without placing orders or consuming AI quota."""
        if shadow_funnel is not None:
            shadow_funnel["shadow_signals"] = shadow_funnel.get("shadow_signals", 0) + 1

        today_str = today_et().strftime("%Y-%m-%d")
        if not hasattr(self, "shadow_logged_today"):
            self.shadow_logged_today = set()
        self.shadow_logged_today = {k for k in self.shadow_logged_today if k[0] == today_str}

        sym = cand["symbol"]
        short_strike = safe_float(cand["short_call"]["strike"])
        long_strike = safe_float(cand["long_call"]["strike"])
        short_delta = safe_float((cand["short_call"].get("greeks") or {}).get("delta"))
        spread_ba = safe_float(cand.get("spread_ba_width"), 0.0)
        max_loss = safe_float(
            cand.get("max_loss"),
            round((safe_float(cand["spread_width"]) - safe_float(cand["mid_credit"])) * 100.0, 2),
        )
        dedupe_key = (today_str, sym, short_strike)
        if dedupe_key not in self.shadow_logged_today:
            self.shadow_logged_today.add(dedupe_key)
            note = (
                f"{note_prefix} | width=${cand['spread_width']:.2f}, ba=${spread_ba:.2f}, "
                f"max_loss=${max_loss:.0f}, delta={short_delta:.2f}, "
                f"Spot=${spot:.2f} < SMA200 ${sma_200:.2f}"
            )
            log.info(
                f"[SHADOW BEAR CALL] {sym} ({sector}): {cand['expiration']} "
                f"${short_strike:.2f}/${long_strike:.2f}C "
                f"(width=${cand['spread_width']:.2f}, mid=${cand['mid_credit']:.2f}, "
                f"ba=${spread_ba:.2f}, max_loss=${max_loss:.0f}, "
                f"delta={short_delta:.2f}, RSI={rsi:.1f}, IVR={cand['ivr']:.1f})"
            )
            self.db.log_journal(
                "SHADOW_BEAR_CALL",
                sym,
                sector,
                cand["expiration"],
                cand["short_call"]["symbol"],
                cand["long_call"]["symbol"],
                rsi,
                cand["ivr"],
                cand["mid_credit"],
                0.0,
                0.0,
                note,
            )

    def _evaluate_bear_call_candidates(
        self,
        downtrend_candidates: list[tuple],
        quotes: dict,
        can_open_live: bool,
        active_symbols: set[str],
        active_sectors: set[str],
        active_corr_counts: dict[str, int],
    ) -> tuple[dict[str, int], list[tuple]]:
        """Evaluates downtrending ETFs for live Bear Call execution (when eligible) or shadow fallback logging."""
        bear_funnel: dict[str, int] = {
            "downtrend_eligible": len(downtrend_candidates),
            "near_sma200": 0,
            "rising_sma200": 0,
            "rsi_low": 0,
            "no_chain": 0,
            "ivr_low": 0,
            "delta_miss": 0,
            "no_width": 0,
            "liquidity": 0,
            "credit_low": 0,
            "risk_high": 0,
            "rally_breaker": 0,
            "live_candidates": 0,
            "active_or_cap": 0,
            "shadow_signals": 0,
        }
        live_bear_qualified: list[tuple] = []
        if not downtrend_candidates:
            return bear_funnel, live_bear_qualified

        if self.bear_rally_circuit_breaker_tripped(quotes=quotes):
            bear_funnel["rally_breaker"] = 1
            return bear_funnel, live_bear_qualified

        live_bear_enabled = bool(getattr(config, "ENABLE_LIVE_BEAR_CALLS", False))
        shadow_enabled = bool(getattr(config, "BEAR_CALL_SHADOW_ENABLED", False))
        allowed_bear_syms = set(getattr(config, "BEAR_CALL_ALLOWED_SYMBOLS", ()))

        for item in downtrend_candidates:
            if len(item) == 9:
                sym, sector, corr_group, spot, sma_200, sma_200_prev, atr14, rsi, df = item
            else:
                sym, sector, spot, sma_200, sma_200_prev, atr14, rsi, df = item
                corr_group = config.CORRELATION_GROUPS.get(sym, sector)

            max_spot = sma_200 - (config.SMA200_ATR_BUFFER_MULT * atr14)
            if spot > max_spot:
                bear_funnel["near_sma200"] += 1
                continue

            if sma_200_prev is not None and sma_200 > sma_200_prev:
                bear_funnel["rising_sma200"] += 1
                continue

            if rsi < config.BEAR_CALL_RSI_OVERBOUGHT:
                bear_funnel["rsi_low"] += 1
                continue

            symbol_whitelisted = live_bear_enabled and (sym in allowed_bear_syms)
            slot_available = (
                can_open_live
                and (sym not in active_symbols)
                and (sector not in active_sectors)
                and (active_corr_counts.get(corr_group, 0) < config.MAX_OPEN_PER_CORRELATION_GROUP)
            )

            if not (symbol_whitelisted and slot_available) and not shadow_enabled:
                if symbol_whitelisted and not slot_available:
                    bear_funnel["active_or_cap"] += 1
                continue

            cand = self.select_bear_call_spread(sym, spot, df, funnel=bear_funnel)
            if not cand:
                continue

            if symbol_whitelisted and slot_available:
                bear_funnel["live_candidates"] += 1
                excursion = rsi - config.BEAR_CALL_RSI_OVERBOUGHT
                log.info(
                    f"{sym} ({sector}): Overbought downtrend Bear Call signal! Spot=${spot:.2f} "
                    f"(<= SMA200-ATR ${max_spot:.2f}, SMA200=${sma_200:.2f}), RSI={rsi:.1f}"
                )
                live_bear_qualified.append(
                    (-excursion, -cand["ivr"], sym, sector, corr_group, spot, sma_200, rsi, cand)
                )
            elif shadow_enabled:
                if not live_bear_enabled:
                    prefix = "SHADOW_ONLY"
                elif sym not in allowed_bear_syms:
                    prefix = "SHADOW_NOT_WHITELISTED"
                else:
                    prefix = "SHADOW_CAP_FALLBACK"
                self._record_shadow_bear_call(cand, sector, spot, sma_200, rsi, bear_funnel, note_prefix=prefix)

        return bear_funnel, live_bear_qualified

    def _run_bear_call_shadow_scan(self, downtrend_candidates: list[tuple], quotes: dict) -> dict[str, int]:
        """Backward-compatible strictly log-only Bear Call shadow helper."""
        funnel, _ = self._evaluate_bear_call_candidates(
            downtrend_candidates=downtrend_candidates,
            quotes=quotes,
            can_open_live=False,
            active_symbols=set(),
            active_sectors=set(),
            active_corr_counts={},
        )
        return funnel

    def scan_for_entries(self):
        self.scan_count += 1
        active = self.db.get_active_spreads()
        entries_today = self.db.count_entries_today()
        can_open_live = (
            len(active) < config.MAX_OPEN_POSITIONS
            and entries_today < config.MAX_NEW_ENTRIES_PER_DAY
        )
        live_bear_enabled = bool(getattr(config, "ENABLE_LIVE_BEAR_CALLS", False))
        shadow_bear_enabled = bool(getattr(config, "BEAR_CALL_SHADOW_ENABLED", False))

        if not can_open_live and not shadow_bear_enabled:
            return

        bull_breaker_tripped = self.market_circuit_breaker_tripped() if can_open_live else True
        if bull_breaker_tripped and not (live_bear_enabled or shadow_bear_enabled):
            return

        active_symbols = {p["symbol"] for p in active}
        active_sectors = {p["sector"] for p in active}
        active_corr_counts: dict[str, int] = {}
        for p in active:
            grp = config.CORRELATION_GROUPS.get(p["symbol"], p["sector"])
            active_corr_counts[grp] = active_corr_counts.get(grp, 0) + 1

        quote_symbols = list(dict.fromkeys(list(config.ALL_TICKERS) + ["SPY", "QQQ"]))
        quotes = self.tradier.get_quotes(quote_symbols)
        lowest_rsi_list = []
        qualified_candidates = []
        downtrend_candidates = []
        slope_lookback = max(1, int(config.SMA200_SLOPE_LOOKBACK))
        funnel: dict[str, int] = {
            "active_or_cap": 0,
            "no_data": 0,
            "below_sma200": 0,
            "near_sma200": 0,
            "falling_sma200": 0,
            "rsi_high": 0,
            "no_chain": 0,
            "ivr_low": 0,
            "delta_miss": 0,
            "no_width": 0,
            "liquidity": 0,
            "credit_low": 0,
            "risk_high": 0,
            "ai_veto": 0,
            "unfilled": 0,
            "filled": 0,
        }

        # Stage 1: Evaluate all technical & option-chain candidates before ranking
        for sym in config.ALL_TICKERS:
            sector = config.TICKER_TO_SECTOR.get(sym, "Unclassified")
            corr_group = config.CORRELATION_GROUPS.get(sym, sector)
            if can_open_live:
                if sym in active_symbols or sector in active_sectors:
                    funnel["active_or_cap"] += 1
                    continue
                if active_corr_counts.get(corr_group, 0) >= config.MAX_OPEN_PER_CORRELATION_GROUP:
                    funnel["active_or_cap"] += 1
                    log.info(
                        f"{sym} ({sector}): Skipping — Correlation group '{corr_group}' already at cap "
                        f"({active_corr_counts[corr_group]}/{config.MAX_OPEN_PER_CORRELATION_GROUP})."
                    )
                    continue

            q = quotes.get(sym, {})
            spot = safe_float(q.get("last"), 0.0)
            if spot <= 0:
                funnel["no_data"] += 1
                continue

            df = self.get_daily_history(sym)
            if len(df) < 199:
                funnel["no_data"] += 1
                continue

            # Append today's live price as the latest close so RSI/SMA200 reflect intraday moves
            live_closes = pd.concat([df["close"], pd.Series([spot])], ignore_index=True)
            sma_200 = float(live_closes.tail(200).mean())
            sma_200_prev = (
                float(live_closes.iloc[-(200 + slope_lookback):-slope_lookback].mean())
                if len(live_closes) >= 200 + slope_lookback
                else None
            )
            atr14 = compute_atr(df, 14)
            rsi = compute_rsi(live_closes, config.RSI_PERIOD)
            lowest_rsi_list.append((rsi, sym, spot, sma_200))

            # Check primary trend regime gates first so funnel attribution reflects structural regime clearly
            if spot < sma_200:
                funnel["below_sma200"] += 1
                if live_bear_enabled or shadow_bear_enabled:
                    downtrend_candidates.append((sym, sector, corr_group, spot, sma_200, sma_200_prev, atr14, rsi, df))
                continue

            if not can_open_live or bull_breaker_tripped:
                continue

            min_spot = sma_200 + (config.SMA200_ATR_BUFFER_MULT * atr14)
            if spot < min_spot:
                funnel["near_sma200"] += 1
                if rsi <= config.RSI_OVERSOLD_THRESHOLD:
                    log.info(
                        f"{sym} ({sector}): Skipping — Spot ${spot:.2f} too close to SMA200 "
                        f"(< SMA200 ${sma_200:.2f} + {config.SMA200_ATR_BUFFER_MULT}x ATR ${atr14:.2f} = ${min_spot:.2f}, RSI={rsi:.1f})."
                    )
                continue

            if sma_200_prev is not None and sma_200 < sma_200_prev:
                funnel["falling_sma200"] += 1
                if rsi <= config.RSI_OVERSOLD_THRESHOLD:
                    log.info(
                        f"{sym} ({sector}): Skipping — Falling SMA200 "
                        f"(${sma_200:.2f} < ${sma_200_prev:.2f} {slope_lookback}d ago, RSI={rsi:.1f})."
                    )
                continue

            if rsi > config.RSI_OVERSOLD_THRESHOLD:
                funnel["rsi_high"] += 1
                continue

            log.info(
                f"{sym} ({sector}): Oversold signal! Spot=${spot:.2f} "
                f"(>= SMA200+ATR ${min_spot:.2f}, SMA200=${sma_200:.2f}), RSI={rsi:.1f}"
            )

            candidate = self.select_bull_put_spread(sym, spot, df, sma_200=sma_200, funnel=funnel)
            if not candidate:
                continue

            excursion = config.RSI_OVERSOLD_THRESHOLD - rsi
            qualified_candidates.append(
                (-excursion, -candidate["ivr"], sym, sector, corr_group, spot, sma_200, rsi, candidate)
            )

        # Evaluate Bear Call candidates (live execution when whitelisted & enabled, else shadow fallback)
        shadow_funnel = None
        if (live_bear_enabled or shadow_bear_enabled) and downtrend_candidates:
            shadow_funnel, live_bear_qualified = self._evaluate_bear_call_candidates(
                downtrend_candidates=downtrend_candidates,
                quotes=quotes,
                can_open_live=can_open_live,
                active_symbols=active_symbols,
                active_sectors=active_sectors,
                active_corr_counts=active_corr_counts,
            )
            qualified_candidates.extend(live_bear_qualified)

        # Stage 2: Rank by strongest RSI excursion past threshold (highest IVR tie-breaker) and execute strongest setup
        qualified_candidates.sort(key=lambda item: (item[0], item[1]))

        for _neg_exc, _neg_ivr, sym, sector, corr_group, spot, sma_200, rsi, candidate in qualified_candidates:
            strategy, short_leg, long_leg = _extract_candidate_legs(candidate)
            is_bear_call = (strategy == "BEAR_CALL")

            at_pos_cap = len(self.db.get_active_spreads()) >= config.MAX_OPEN_POSITIONS
            at_day_cap = entries_today >= config.MAX_NEW_ENTRIES_PER_DAY
            at_grp_cap = (
                sym in active_symbols
                or sector in active_sectors
                or active_corr_counts.get(corr_group, 0) >= config.MAX_OPEN_PER_CORRELATION_GROUP
            )

            if at_pos_cap or at_day_cap or at_grp_cap:
                if at_grp_cap and not (at_pos_cap or at_day_cap):
                    funnel["active_or_cap"] += 1
                    if active_corr_counts.get(corr_group, 0) >= config.MAX_OPEN_PER_CORRELATION_GROUP:
                        log.info(
                            f"{sym} ({sector}): Skipping — Correlation group '{corr_group}' already at cap "
                            f"({active_corr_counts[corr_group]}/{config.MAX_OPEN_PER_CORRELATION_GROUP})."
                        )
                if is_bear_call and shadow_bear_enabled:
                    fallback_note = (
                        "SHADOW_DAILY_CAP_FALLBACK"
                        if at_day_cap
                        else ("SHADOW_POS_CAP_FALLBACK" if at_pos_cap else "SHADOW_GROUP_CAP_FALLBACK")
                    )
                    self._record_shadow_bear_call(
                        candidate, sector, spot, sma_200, rsi, shadow_funnel, note_prefix=fallback_note
                    )
                continue

            short_strike = safe_float(short_leg["strike"])
            cached_rejection = self.db.get_cached_setup_rejection(sym, short_strike)
            if cached_rejection is not None:
                funnel["ai_veto"] += 1
                log.info(
                    f"{sym}: Skipping — Setup @ ${short_strike:.2f} short strike already rejected today ({cached_rejection})"
                )
                continue

            veto, news_reason = (
                self.ai.should_veto_news(sym, sector, strategy="BEAR_CALL")
                if is_bear_call
                else self.ai.should_veto_news(sym, sector)
            )
            if veto:
                funnel["ai_veto"] += 1
                log.info(f"{sym}: Gemini NEWS VETO — {news_reason}")
                if not hasattr(self, "veto_logged_keys"):
                    self.veto_logged_keys = set()
                macro_bucket = self.db.current_macro_bucket()
                self.veto_logged_keys = {k for k in self.veto_logged_keys if k[0] == macro_bucket}
                veto_key = (macro_bucket, sym, news_reason)
                if veto_key not in self.veto_logged_keys:
                    self.veto_logged_keys.add(veto_key)
                    self.db.log_journal(
                        "VETO_NEWS", sym, sector, candidate["expiration"],
                        short_symbol=short_leg["symbol"],
                        long_symbol=long_leg["symbol"],
                        rsi=rsi, ivr=candidate["ivr"], notes=news_reason
                    )
                continue

            approved, review_reason = self.ai.review_trade_setup(candidate, spot, sma_200, rsi)
            if not approved:
                funnel["ai_veto"] += 1
                log.info(f"{sym}: Gemini SETUP REJECTED — {review_reason}")
                self.db.log_journal(
                    "VETO_SETUP", sym, sector, candidate["expiration"],
                    short_symbol=short_leg["symbol"],
                    long_symbol=long_leg["symbol"],
                    rsi=rsi, ivr=candidate["ivr"], notes=review_reason
                )
                continue

            ai_summary = f"News: {news_reason} | Setup: {review_reason}"
            journal_notes = f"[BEAR_CALL] {ai_summary}" if is_bear_call else ai_summary
            log.info(f"{sym}: Gemini CLEARED ({journal_notes}) | Attempting fill...")
            fill_credit = self.walk_and_fill_spread(candidate)

            if fill_credit:
                funnel["filled"] += 1
                short_symbol = short_leg["symbol"]
                long_symbol = long_leg["symbol"]
                # Persist the position BEFORE placing the TP so it can never be orphaned from state
                self.db.add_spread({
                    "symbol": sym,
                    "sector": sector,
                    "expiration": candidate["expiration"],
                    "short_symbol": short_symbol,
                    "long_symbol": long_symbol,
                    "spread_width": candidate["spread_width"],
                    "spread_type": strategy,
                    "quantity": 1,
                    "entry_credit": fill_credit,
                    "tp_order_id": "",
                    "opened_at": datetime.now(ET).isoformat(),
                    "entry_rsi": rsi,
                    "entry_ivr": candidate["ivr"],
                    "ai_notes": journal_notes
                })
                self.db.log_journal(
                    "OPEN", sym, sector, candidate["expiration"],
                    short_symbol, long_symbol, rsi, candidate["ivr"], fill_credit, 0.0, 0.0, journal_notes
                )
                tp_order_id = self.place_take_profit(sym, short_symbol, long_symbol, fill_credit, 1)
                if tp_order_id:
                    self.db.update_tp_order(sym, tp_order_id)
                active_symbols.add(sym)
                active_sectors.add(sector)
                active_corr_counts[corr_group] = active_corr_counts.get(corr_group, 0) + 1
                entries_today += 1
            else:
                funnel["unfilled"] += 1

        # Every 5 scans (~15 mins) — or whenever candidates reached Stage 2 / shadow signals fired — log heartbeat & funnel
        if (
            self.scan_count % 5 == 1
            or qualified_candidates
            or (shadow_funnel and shadow_funnel.get("shadow_signals", 0) > 0)
        ):
            if lowest_rsi_list:
                top5 = sorted(lowest_rsi_list)[:5]
                summary = ", ".join([f"{s} (RSI {r:.1f}, ${p:.2f}/SMA200 ${m:.2f})" for r, s, p, m in top5])
                log.info(f"Heartbeat Watchlist Top-5 Lowest RSI (live): {summary}")
            log.info(
                f"Heartbeat Scan Funnel ({len(config.ALL_TICKERS)} ETFs): "
                f"{self.format_scan_funnel(funnel)}"
            )
            if shadow_funnel is not None:
                log.info(
                    f"Heartbeat Bear Call Shadow Funnel: "
                    f"{self.format_bear_shadow_funnel(shadow_funnel)}"
                )

    def run(self):
        log.info("Starting BullPutBot loop...")
        while True:
            try:
                now_et = datetime.now(ET)
                current_t = now_et.time()

                if now_et.weekday() >= 5:
                    time.sleep(300)
                    continue

                if config.EXIT_START_TIME <= current_t <= config.EXIT_END_TIME:
                    try:
                        entries_blocked = self.check_kill_switch()
                    except Exception as e:
                        log.error(f"Kill-switch equity check failed ({e}); blocking entries this cycle (fail-closed).")
                        entries_blocked = True

                    if self.tradier.get_market_state() == "open":
                        self.manage_exits()
                        if not entries_blocked and config.ENTRY_START_TIME <= current_t <= config.ENTRY_END_TIME:
                            self.scan_for_entries()

                time.sleep(config.SCAN_INTERVAL_SECONDS)

            except Exception as e:
                log.exception(f"Unexpected error in main loop: {e}")
                time.sleep(30)


if __name__ == "__main__":
    BullPutBot().run()