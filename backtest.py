#!/usr/bin/env python3
"""
Standalone 10-Year Synthetic Mechanical Backtester (2016-2026)
==============================================================
Evaluates pure mechanical credit-spread rules (excluding Gemini news veto / FreeNewsAPI)
across all 26 ETFs in `config.WATCHLIST_BY_SECTOR` for three portfolios:
  1. Bull Put Credit Spreads Only
  2. Bear Call Credit Spreads Only
  3. Combined Bull Put + Bear Call Portfolio

Imports indicator functions (`compute_rsi`, `compute_atr`, `compute_iv_rank`) and
`TradierClient` directly from `bot.py` and strategy thresholds from `config.py`
so there is zero rule drift from the live bot.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

import config
import bot
from bot import TradierClient, compute_atr, compute_iv_rank, compute_rsi

# Keep stdout and bot.log free of routine INFO chatter from bot.py while preserving warnings/errors
logging.getLogger("BullPutBot").setLevel(logging.WARNING)


# ==============================================================================
# 1. BLACK-SCHOLES EUROPEAN OPTION PRICING & DELTA (ZERO HEAVY DEPENDENCIES)
# ==============================================================================
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function using math.erf."""
    return 0.5 * (1.0 + math.erf(x * _INV_SQRT_2))


def bs_price_and_delta(
    spot: float,
    strike: float,
    dte_days: int,
    rate: float,
    sigma: float,
    option_type: str,
) -> tuple[float, float]:
    """Price and delta of a European call or put via Black-Scholes.

    Args:
        spot: Underlying ETF close price (S > 0).
        strike: Option strike price (K > 0).
        dte_days: Calendar days to expiration.
        rate: Annualized risk-free interest rate (e.g. 0.04).
        sigma: Annualized volatility (e.g. 20d realized vol * skew multiplier).
        option_type: "put" or "call".

    Returns:
        (option_price, option_delta)
    """
    is_call = option_type == "call"
    if spot <= 0.0 or strike <= 0.0:
        return 0.0, 0.0

    t_years = dte_days / 365.0
    if t_years <= 0.0 or sigma <= 1e-8:
        if is_call:
            price = max(0.0, spot - strike)
            delta = 1.0 if spot > strike else (0.5 if spot == strike else 0.0)
        else:
            price = max(0.0, strike - spot)
            delta = -1.0 if spot < strike else (-0.5 if spot == strike else 0.0)
        return price, delta

    sqrt_t = math.sqrt(t_years)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma * sigma) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    disc = math.exp(-rate * t_years)

    if is_call:
        nd1 = norm_cdf(d1)
        nd2 = norm_cdf(d2)
        price = max(0.0, spot * nd1 - strike * disc * nd2)
        delta = nd1
    else:
        n_neg_d1 = norm_cdf(-d1)
        n_neg_d2 = norm_cdf(-d2)
        price = max(0.0, strike * disc * n_neg_d2 - spot * n_neg_d1)
        delta = norm_cdf(d1) - 1.0

    return price, delta


def bs_spread_value(
    spot: float,
    short_strike: float,
    long_strike: float,
    dte_days: int,
    rate: float,
    sigma: float,
    option_type: str,
) -> float:
    """Mark-to-market mid value of a vertical credit spread (clamped to [0, width])."""
    width = abs(short_strike - long_strike)
    short_price, _ = bs_price_and_delta(spot, short_strike, dte_days, rate, sigma, option_type)
    long_price, _ = bs_price_and_delta(spot, long_strike, dte_days, rate, sigma, option_type)
    raw_val = short_price - long_price
    return min(width, max(0.0, round(raw_val, 2)))


# ==============================================================================
# 2. HISTORICAL DATA FETCHING & LOCAL CSV CACHE (.backtest_cache/<SYMBOL>.csv)
# ==============================================================================
def fetch_ticker_history_from_tradier(client: TradierClient, symbol: str, lookback_days: int) -> pd.DataFrame:
    """Fetch 10+ years of daily OHLCV bars via TradierClient using .env credentials."""
    fetch_fn = getattr(client, "get_daily_history", None) or client.get_history
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            df = fetch_fn(symbol, days=lookback_days)
            if df is not None and not df.empty:
                df = df.copy()
                df["date"] = df["date"].astype(str)
                df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
                return df
            return pd.DataFrame()
        except Exception as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(0.75 * attempt)
    if last_err is not None:
        raise last_err
    return pd.DataFrame()


def load_or_fetch_histories(
    symbols: list[str],
    cache_dir: Path,
    start_date: date,
    refresh_cache: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load cached OHLCV CSVs from `.backtest_cache/<SYMBOL>.csv` or fetch via TradierClient."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Request ~450 calendar days of warm-up prior to start_date for SMA200 + 5d slope + 252d HV rank
    warmup_start = start_date - timedelta(days=460)
    today = bot.today_et()
    lookback_days = max(4500, (today - warmup_start).days + 15)

    client: TradierClient | None = None
    histories: dict[str, pd.DataFrame] = {}
    fetched_count = 0

    for idx, sym in enumerate(symbols):
        csv_path = cache_dir / f"{sym}.csv"
        df: pd.DataFrame | None = None

        if csv_path.exists() and not refresh_cache:
            try:
                cached = pd.read_csv(csv_path)
                req_cols = {"date", "open", "high", "low", "close"}
                if not cached.empty and req_cols.issubset(set(cached.columns)):
                    cached["date"] = cached["date"].astype(str)
                    for col in ["open", "high", "low", "close", "volume"]:
                        if col in cached.columns:
                            cached[col] = pd.to_numeric(cached[col], errors="coerce")
                    cached = (
                        cached.dropna(subset=["open", "high", "low", "close"])
                        .sort_values("date")
                        .drop_duplicates(subset=["date"])
                        .reset_index(drop=True)
                    )
                    if not cached.empty:
                        df = cached
            except Exception as exc:
                print(f"[WARN] Cache read failed for {sym} ({exc}); re-fetching from Tradier...", file=sys.stderr)

        if df is None:
            if client is None:
                client = TradierClient()
            if fetched_count > 0:
                time.sleep(0.12)
            df = fetch_ticker_history_from_tradier(client, sym, lookback_days=lookback_days)
            fetched_count += 1
            if df.empty:
                raise RuntimeError(f"Tradier returned empty daily history for {sym}.")
            df.to_csv(csv_path, index=False)
            print(
                f"  Cached {sym:<4s} ({idx + 1:>2d}/{len(symbols)}): "
                f"{len(df):>4d} daily bars [{df['date'].iloc[0]} -> {df['date'].iloc[-1]}]"
            )

        histories[sym] = df

    return histories


# ==============================================================================
# 3. PRECOMPUTED DAILY SNAPSHOTS USING EXACT `bot.py` INDICATOR FUNCTIONS
# ==============================================================================
@dataclass(slots=True)
class TickerDayBar:
    spot: float
    prev_close: float
    hv20: float
    sma200: float | None
    sma200_prev: float | None
    atr14_prior: float | None
    rsi: float | None
    ivr: float | None


def build_daily_feature_map(
    histories: dict[str, pd.DataFrame],
    sim_start_str: str,
    sim_end_str: str,
    sma_slope_days: int,
    sma_atr_buffer: float,
    rsi_bull: float,
    rsi_bear: float,
) -> tuple[list[str], dict[str, dict[str, TickerDayBar]]]:
    """Precomputes daily features across `[sim_start_str, sim_end_str]` with zero look-ahead.

    Uses `compute_rsi`, `compute_atr`, and `compute_iv_rank` imported directly from `bot.py`.
    """
    if "SPY" not in histories:
        raise RuntimeError("SPY history is required to anchor U.S. trading dates and circuit breakers.")

    spy_dates = histories["SPY"]["date"].tolist()
    trading_dates = [d for d in spy_dates if sim_start_str <= d <= sim_end_str]
    trading_date_set = set(trading_dates)

    slope_lb = max(1, int(sma_slope_days))
    rsi_period = int(config.RSI_PERIOD)
    feature_map: dict[str, dict[str, TickerDayBar]] = {}

    for sym, df in histories.items():
        dates = df["date"].tolist()
        closes = df["close"].to_numpy(dtype=float)
        n = len(df)

        # 20-day rolling annualized realized volatility at day t's close (exact match to bot.compute_iv_rank)
        log_ret = pd.Series(closes).pipe(lambda s: np.log(s / s.shift(1)))
        hv20_arr = (log_ret.rolling(20).std() * np.sqrt(252.0)).to_numpy(dtype=float)
        sma200_arr = pd.Series(closes).rolling(200).mean().to_numpy(dtype=float)

        is_market_anchor = sym in ("SPY", "QQQ")
        sym_bars: dict[str, TickerDayBar] = {}

        for i in range(1, n):
            d_str = dates[i]
            if d_str not in trading_date_set:
                continue

            spot = float(closes[i])
            prev_close = float(closes[i - 1])
            hv_raw = float(hv20_arr[i])
            hv20 = hv_raw if not math.isnan(hv_raw) and hv_raw > 0.0 else 0.0

            sma_now = float(sma200_arr[i]) if i >= 199 and not math.isnan(sma200_arr[i]) else None
            sma_prev = (
                float(sma200_arr[i - slope_lb])
                if i >= 199 + slope_lb and not math.isnan(sma200_arr[i - slope_lb])
                else None
            )

            atr14_prior: float | None = None
            rsi_val: float | None = None
            ivr_val: float | None = None

            # SPY & QQQ always need prior 14-day ATR for the daily directional circuit breaker
            need_atr = is_market_anchor and i >= 15
            bull_trend_possible = (
                sma_now is not None
                and spot >= sma_now
                and (sma_prev is None or sma_now >= sma_prev)
                and i >= 15
            )
            bear_trend_possible = (
                sma_now is not None
                and spot <= sma_now
                and (sma_prev is None or sma_now <= sma_prev)
                and i >= 15
            )

            if need_atr or bull_trend_possible or bear_trend_possible:
                # 15 prior rows [i-15 : i] produces exact 14 prior True Ranges (zero look-ahead, matches bot.py)
                atr14_prior = compute_atr(df.iloc[max(0, i - 15) : i], 14)

            if atr14_prior is not None and sma_now is not None and hv20 > 0.0:
                passes_bull_regime = bull_trend_possible and (spot >= sma_now + sma_atr_buffer * atr14_prior)
                passes_bear_regime = bear_trend_possible and (spot <= sma_now - sma_atr_buffer * atr14_prior)
                if passes_bull_regime or passes_bear_regime:
                    # Exact bot.py indicator calls on trailing history up to day t
                    rsi_val = compute_rsi(df["close"].iloc[max(0, i - 380) : i + 1], rsi_period)
                    if (passes_bull_regime and rsi_val <= rsi_bull) or (passes_bear_regime and rsi_val >= rsi_bear):
                        ivr_val = compute_iv_rank(df.iloc[max(0, i - 275) : i], hv20)

            sym_bars[d_str] = TickerDayBar(
                spot=spot,
                prev_close=prev_close,
                hv20=hv20,
                sma200=sma_now,
                sma200_prev=sma_prev,
                atr14_prior=atr14_prior,
                rsi=rsi_val,
                ivr=ivr_val,
            )

        feature_map[sym] = sym_bars

    return trading_dates, feature_map


# ==============================================================================
# 4. SYNTHETIC OPTION CHAIN & SPREAD CANDIDATE SELECTION
# ==============================================================================
@dataclass(slots=True)
class SpreadCandidate:
    strategy: str          # "BULL_PUT" or "BEAR_CALL"
    option_type: str       # "put" or "call"
    symbol: str
    sector: str
    corr_group: str
    expiration: str
    exp_date: date
    entry_dte: int
    spot: float
    sma200: float
    atr14: float
    rsi: float
    hv20: float
    ivr: float
    short_strike: float
    long_strike: float
    spread_width: float
    short_delta: float
    mid_credit: float
    max_risk_dollars: float
    rank_excursion: float  # RSI points past threshold (higher = stronger mean-reversion signal)


def synthetic_friday_expirations(today: date, dte_min: int, dte_max: int) -> list[tuple[int, int, date]]:
    """Generate weekly Friday option expirations inside `[dte_min, dte_max]`, sorted by `abs(dte - 37)`."""
    exps: list[tuple[int, int, date]] = []
    start_d = today + timedelta(days=dte_min)
    # Advance to the first Friday >= start_d (weekday 4 == Friday)
    days_until_friday = (4 - start_d.weekday()) % 7
    cur = start_d + timedelta(days=days_until_friday)
    end_d = today + timedelta(days=dte_max)
    while cur <= end_d:
        dte = (cur - today).days
        exps.append((abs(dte - 37), dte, cur))
        cur += timedelta(days=7)
    exps.sort(key=lambda item: (item[0], item[1]))
    return exps


def generate_strike_grid(spot: float, option_type: str) -> list[float]:
    """Generate realistic $0.50 (< $100 spot) or $1.00 (>= $100 spot) option strikes on the OTM side."""
    step = 0.50 if spot < 100.0 else 1.00
    if option_type == "put":
        low = max(step, math.floor((spot * 0.60) / step) * step)
        high = math.ceil((spot * 1.05) / step) * step
    else:
        low = max(step, math.floor((spot * 0.95) / step) * step)
        high = math.ceil((spot * 1.45) / step) * step

    count = int(round((high - low) / step)) + 1
    return [round(low + k * step, 2) for k in range(max(0, count))]


def select_synthetic_spread(
    strategy: str,
    symbol: str,
    sector: str,
    corr_group: str,
    today: date,
    bar: TickerDayBar,
    params: argparse.Namespace,
) -> SpreadCandidate | None:
    """Mirrors `select_bull_put_spread` / `select_bear_call_spread` in `bot.py` using Black-Scholes."""
    assert bar.sma200 is not None and bar.atr14_prior is not None
    assert bar.rsi is not None and bar.ivr is not None

    if bar.ivr < params.min_ivr:
        return None

    is_bull_put = strategy == "BULL_PUT"
    option_type = "put" if is_bull_put else "call"
    target_delta = -abs(params.target_delta) if is_bull_put else abs(params.target_delta)
    sigma_eff = bar.hv20 * (params.put_skew if is_bull_put else params.call_skew)
    if sigma_eff <= 0.0:
        return None

    valid_exps = synthetic_friday_expirations(today, config.TARGET_DTE_MIN, config.TARGET_DTE_MAX)
    if not valid_exps:
        return None

    strikes = generate_strike_grid(bar.spot, option_type)
    if not strikes:
        return None

    for _, dte, exp_date in valid_exps:
        # Price all candidate strikes once for this expiration
        chain: list[tuple[float, float, float]] = []
        for k in strikes:
            price, delta = bs_price_and_delta(bar.spot, k, dte, params.risk_free_rate, sigma_eff, option_type)
            chain.append((k, price, delta))

        short_candidates: list[tuple[float, float, float, float]] = []
        for k, price, delta in chain:
            if is_bull_put and config.REQUIRE_SHORT_BELOW_SMA200 and k > bar.sma200:
                continue
            delta_diff = abs(delta - target_delta)
            if delta_diff <= params.delta_tol:
                short_candidates.append((delta_diff, k, price, delta))

        if not short_candidates:
            continue

        short_candidates.sort(key=lambda x: x[0])
        price_by_strike = {k: price for k, price, _ in chain}

        for _, short_k, short_price, short_delta in short_candidates:
            if round(short_price, 2) <= 0.0:
                continue

            # Build protective long leg candidates within [SPREAD_WIDTH_MIN, SPREAD_WIDTH_MAX]
            long_candidates: list[tuple[float, float, float]] = []
            for k, long_price, _ in chain:
                width = round(short_k - k, 2) if is_bull_put else round(k - short_k, 2)
                if config.SPREAD_WIDTH_MIN <= width <= config.SPREAD_WIDTH_MAX:
                    long_candidates.append((width, k, long_price))

            if not long_candidates:
                continue

            # Test protective widths from widest ($5.00) to narrowest ($2.00), matching bot.py
            long_candidates.sort(key=lambda x: x[0], reverse=True)
            for actual_width, long_k, _ in long_candidates:
                long_price = price_by_strike[long_k]
                if round(long_price, 4) <= 0.0:
                    continue

                mid_credit = round(short_price - long_price, 2)
                min_credit_req = round(actual_width * params.min_credit_pct, 2)
                max_loss = round((actual_width - mid_credit) * 100.0, 2)

                if mid_credit >= min_credit_req and max_loss <= params.max_risk:
                    rank_excursion = (
                        (params.rsi_bull - bar.rsi) if is_bull_put else (bar.rsi - params.rsi_bear)
                    )
                    return SpreadCandidate(
                        strategy=strategy,
                        option_type=option_type,
                        symbol=symbol,
                        sector=sector,
                        corr_group=corr_group,
                        expiration=exp_date.isoformat(),
                        exp_date=exp_date,
                        entry_dte=dte,
                        spot=bar.spot,
                        sma200=bar.sma200,
                        atr14=bar.atr14_prior,
                        rsi=bar.rsi,
                        hv20=bar.hv20,
                        ivr=bar.ivr,
                        short_strike=short_k,
                        long_strike=long_k,
                        spread_width=actual_width,
                        short_delta=short_delta,
                        mid_credit=mid_credit,
                        max_risk_dollars=max_loss,
                        rank_excursion=rank_excursion,
                    )

    return None


# ==============================================================================
# 5. DAY-BY-DAY BACKTEST SIMULATION ENGINE
# ==============================================================================
@dataclass
class OpenPosition:
    strategy: str
    option_type: str
    symbol: str
    sector: str
    corr_group: str
    entry_date: date
    expiration: str
    exp_date: date
    entry_dte: int
    entry_spot: float
    entry_sma200: float
    entry_atr14: float
    entry_rsi: float
    entry_hv20: float
    entry_ivr: float
    short_strike: float
    long_strike: float
    spread_width: float
    short_delta: float
    entry_credit: float
    max_risk_dollars: float
    stop_breaches: int = 0
    last_spot: float = 0.0
    last_hv20: float = 0.0


@dataclass
class ClosedTrade:
    portfolio: str
    trade_id: int
    strategy: str
    symbol: str
    sector: str
    correlation_group: str
    entry_date: str
    exit_date: str
    expiration: str
    hold_days: int
    entry_dte: int
    exit_dte: int
    entry_spot: float
    exit_spot: float
    entry_sma200: float
    entry_atr14: float
    entry_rsi: float
    entry_hv20: float
    exit_hv20: float
    entry_ivr: float
    short_strike: float
    long_strike: float
    spread_width: float
    short_delta: float
    entry_credit: float
    exit_debit: float
    slippage_per_share: float
    gross_pnl_dollars: float
    realized_pnl_dollars: float
    max_risk_dollars: float
    exit_reason: str


@dataclass
class PortfolioResult:
    name: str
    label: str
    trades: list[ClosedTrade]
    open_positions_at_end: list[OpenPosition]
    open_unrealized_pnl: float
    max_drawdown_mtm: float
    max_drawdown_realized: float
    sim_start: date
    sim_end: date


def check_directional_circuit_breakers(
    d_str: str,
    feature_map: dict[str, dict[str, TickerDayBar]],
) -> tuple[bool, bool]:
    """Check SPY/QQQ daily move vs. 1.5 * ATR14 (downside-only for Bull Puts, upside-only for Bear Calls)."""
    bull_tripped = False
    bear_tripped = False
    mult = config.MARKET_ATR_MULTIPLIER

    for idx_sym in ("SPY", "QQQ"):
        bar = feature_map.get(idx_sym, {}).get(d_str)
        if bar is None or bar.atr14_prior is None or bar.atr14_prior <= 0.0 or bar.prev_close <= 0.0:
            continue
        daily_move = bar.spot - bar.prev_close
        threshold = mult * bar.atr14_prior
        if daily_move < -threshold:
            bull_tripped = True
        if daily_move > threshold:
            bear_tripped = True

    return bull_tripped, bear_tripped


def run_portfolio_simulation(
    portfolio_name: str,
    portfolio_label: str,
    allow_bull_put: bool,
    allow_bear_call: bool,
    trading_dates: list[str],
    feature_map: dict[str, dict[str, TickerDayBar]],
    params: argparse.Namespace,
) -> PortfolioResult:
    """Simulate day-by-day portfolio execution with zero look-ahead bias."""
    open_positions: list[OpenPosition] = []
    closed_trades: list[ClosedTrade] = []

    realized_cum_pnl = 0.0
    peak_realized_eq = config.STARTING_CAPITAL
    max_dd_realized = 0.0

    peak_mtm_eq = config.STARTING_CAPITAL
    max_dd_mtm = 0.0

    for d_str in trading_dates:
        today = date.fromisoformat(d_str)

        # ------------------------------------------------------------------
        # Step 1: Manage open positions FIRST at day t's close
        # ------------------------------------------------------------------
        still_open: list[OpenPosition] = []
        for pos in open_positions:
            bar = feature_map.get(pos.symbol, {}).get(d_str)
            spot_t = bar.spot if bar is not None else pos.last_spot
            hv20_t = bar.hv20 if (bar is not None and bar.hv20 > 0.0) else pos.last_hv20
            pos.last_spot = spot_t
            pos.last_hv20 = hv20_t

            dte_rem = (pos.exp_date - today).days
            skew = params.put_skew if pos.option_type == "put" else params.call_skew
            sigma_eff = hv20_t * skew
            spread_val = bs_spread_value(
                spot_t,
                pos.short_strike,
                pos.long_strike,
                dte_rem,
                params.risk_free_rate,
                sigma_eff,
                pos.option_type,
            )

            tp_target = round(pos.entry_credit * (1.0 - params.tp_pct), 4)
            sl_trigger = round(pos.entry_credit * params.sl_mult, 4)

            exit_reason: str | None = None
            if spread_val <= tp_target + 1e-9:
                exit_reason = "TAKE_PROFIT"
            else:
                stop_confirmed = False
                req_sl_confirm = (
                    params.bear_sl_confirm_days
                    if pos.strategy == "BEAR_CALL"
                    else params.sl_confirm_days
                )
                if spread_val >= sl_trigger - 1e-9:
                    pos.stop_breaches += 1
                    if pos.stop_breaches >= req_sl_confirm:
                        stop_confirmed = True
                else:
                    pos.stop_breaches = 0

                time_stop_hit = dte_rem <= params.time_stop_dte
                if stop_confirmed:
                    exit_reason = "STOP_LOSS"
                elif time_stop_hit:
                    exit_reason = "TIME_STOP"

            if exit_reason is not None:
                gross_pnl = round((pos.entry_credit - spread_val) * 100.0, 2)
                net_pnl = round((pos.entry_credit - spread_val - params.slippage) * 100.0, 2)
                realized_cum_pnl = round(realized_cum_pnl + net_pnl, 2)
                realized_eq = config.STARTING_CAPITAL + realized_cum_pnl
                if realized_eq > peak_realized_eq:
                    peak_realized_eq = realized_eq
                dd_real = peak_realized_eq - realized_eq
                if dd_real > max_dd_realized:
                    max_dd_realized = dd_real

                closed_trades.append(
                    ClosedTrade(
                        portfolio=portfolio_name,
                        trade_id=len(closed_trades) + 1,
                        strategy=pos.strategy,
                        symbol=pos.symbol,
                        sector=pos.sector,
                        correlation_group=pos.corr_group,
                        entry_date=pos.entry_date.isoformat(),
                        exit_date=d_str,
                        expiration=pos.expiration,
                        hold_days=(today - pos.entry_date).days,
                        entry_dte=pos.entry_dte,
                        exit_dte=dte_rem,
                        entry_spot=round(pos.entry_spot, 2),
                        exit_spot=round(spot_t, 2),
                        entry_sma200=round(pos.entry_sma200, 2),
                        entry_atr14=round(pos.entry_atr14, 2),
                        entry_rsi=round(pos.entry_rsi, 2),
                        entry_hv20=round(pos.entry_hv20, 4),
                        exit_hv20=round(hv20_t, 4),
                        entry_ivr=round(pos.entry_ivr, 1),
                        short_strike=pos.short_strike,
                        long_strike=pos.long_strike,
                        spread_width=pos.spread_width,
                        short_delta=round(pos.short_delta, 4),
                        entry_credit=pos.entry_credit,
                        exit_debit=spread_val,
                        slippage_per_share=params.slippage,
                        gross_pnl_dollars=gross_pnl,
                        realized_pnl_dollars=net_pnl,
                        max_risk_dollars=pos.max_risk_dollars,
                        exit_reason=exit_reason,
                    )
                )
            else:
                still_open.append(pos)

        open_positions = still_open

        # ------------------------------------------------------------------
        # Step 2 & 3: Check directional circuit breakers & scan candidates
        # ------------------------------------------------------------------
        entries_today = 0
        if len(open_positions) < params.max_open and entries_today < params.max_per_day:
            bull_breaker, bear_breaker = check_directional_circuit_breakers(d_str, feature_map)
            can_scan_bull = allow_bull_put and not bull_breaker
            can_scan_bear = allow_bear_call and not bear_breaker

            if can_scan_bull or can_scan_bear:
                active_symbols = {p.symbol for p in open_positions}
                active_sectors = {p.sector for p in open_positions}
                active_corr_counts: dict[str, int] = {}
                for p in open_positions:
                    active_corr_counts[p.corr_group] = active_corr_counts.get(p.corr_group, 0) + 1

                bear_allowed_syms = set(getattr(config, "BEAR_CALL_ALLOWED_SYMBOLS", config.ALL_TICKERS))
                qualified: list[SpreadCandidate] = []
                for sym in config.ALL_TICKERS:
                    sector = config.TICKER_TO_SECTOR[sym]
                    corr_group = config.CORRELATION_GROUPS.get(sym, sector)
                    if sym in active_symbols or sector in active_sectors:
                        continue
                    if active_corr_counts.get(corr_group, 0) >= params.max_per_corr:
                        continue

                    bar = feature_map.get(sym, {}).get(d_str)
                    if (
                        bar is None
                        or bar.sma200 is None
                        or bar.atr14_prior is None
                        or bar.rsi is None
                    ):
                        continue

                    # Bull Put setup check: Spot >= SMA200 + 0.5*ATR14, rising SMA200, RSI <= threshold
                    if (
                        can_scan_bull
                        and bar.ivr is not None
                        and bar.spot >= bar.sma200 + params.sma_atr_buffer * bar.atr14_prior
                    ):
                        if (bar.sma200_prev is None or bar.sma200 >= bar.sma200_prev) and bar.rsi <= params.rsi_bull:
                            cand = select_synthetic_spread("BULL_PUT", sym, sector, corr_group, today, bar, params)
                            if cand is not None:
                                qualified.append(cand)

                    # Bear Call setup check: Spot <= SMA200 - 0.5*ATR14, falling SMA200, RSI >= threshold (whitelisted ETFs)
                    if (
                        can_scan_bear
                        and sym in bear_allowed_syms
                        and bar.ivr is not None
                        and bar.spot <= bar.sma200 - params.sma_atr_buffer * bar.atr14_prior
                    ):
                        if (bar.sma200_prev is None or bar.sma200 <= bar.sma200_prev) and bar.rsi >= params.rsi_bear:
                            cand = select_synthetic_spread("BEAR_CALL", sym, sector, corr_group, today, bar, params)
                            if cand is not None:
                                qualified.append(cand)

                # Rank by strongest RSI excursion past threshold (lowest RSI for Bull Put / highest RSI for Bear Call),
                # then highest IVR tie-breaker (matching bot.py Stage 2 ranking)
                qualified.sort(key=lambda c: (-c.rank_excursion, -c.ivr, config.ALL_TICKERS.index(c.symbol)))

                for cand in qualified:
                    if len(open_positions) >= params.max_open or entries_today >= params.max_per_day:
                        break
                    if cand.symbol in active_symbols or cand.sector in active_sectors:
                        continue
                    if active_corr_counts.get(cand.corr_group, 0) >= params.max_per_corr:
                        continue

                    open_positions.append(
                        OpenPosition(
                            strategy=cand.strategy,
                            option_type=cand.option_type,
                            symbol=cand.symbol,
                            sector=cand.sector,
                            corr_group=cand.corr_group,
                            entry_date=today,
                            expiration=cand.expiration,
                            exp_date=cand.exp_date,
                            entry_dte=cand.entry_dte,
                            entry_spot=cand.spot,
                            entry_sma200=cand.sma200,
                            entry_atr14=cand.atr14,
                            entry_rsi=cand.rsi,
                            entry_hv20=cand.hv20,
                            entry_ivr=cand.ivr,
                            short_strike=cand.short_strike,
                            long_strike=cand.long_strike,
                            spread_width=cand.spread_width,
                            short_delta=cand.short_delta,
                            entry_credit=cand.mid_credit,
                            max_risk_dollars=cand.max_risk_dollars,
                            last_spot=cand.spot,
                            last_hv20=cand.hv20,
                        )
                    )
                    active_symbols.add(cand.symbol)
                    active_sectors.add(cand.sector)
                    active_corr_counts[cand.corr_group] = active_corr_counts.get(cand.corr_group, 0) + 1
                    entries_today += 1

        # ------------------------------------------------------------------
        # End-of-day mark-to-market equity curve for true portfolio drawdown
        # ------------------------------------------------------------------
        unrealized_mtm = 0.0
        for pos in open_positions:
            dte_rem = (pos.exp_date - today).days
            skew = params.put_skew if pos.option_type == "put" else params.call_skew
            val = bs_spread_value(
                pos.last_spot,
                pos.short_strike,
                pos.long_strike,
                dte_rem,
                params.risk_free_rate,
                pos.last_hv20 * skew,
                pos.option_type,
            )
            # Include half round-trip slippage accrued on entry for open mark-to-market
            unrealized_mtm += (pos.entry_credit - val - 0.5 * params.slippage) * 100.0

        mtm_equity = config.STARTING_CAPITAL + realized_cum_pnl + unrealized_mtm
        if mtm_equity > peak_mtm_eq:
            peak_mtm_eq = mtm_equity
        dd_mtm = peak_mtm_eq - mtm_equity
        if dd_mtm > max_dd_mtm:
            max_dd_mtm = dd_mtm

    # Compute final unrealized MTM of any positions still open on the last trading day
    sim_start_dt = date.fromisoformat(trading_dates[0])
    sim_end_dt = date.fromisoformat(trading_dates[-1])
    final_unrealized = 0.0
    for pos in open_positions:
        dte_rem = (pos.exp_date - sim_end_dt).days
        skew = params.put_skew if pos.option_type == "put" else params.call_skew
        val = bs_spread_value(
            pos.last_spot,
            pos.short_strike,
            pos.long_strike,
            dte_rem,
            params.risk_free_rate,
            pos.last_hv20 * skew,
            pos.option_type,
        )
        final_unrealized += round((pos.entry_credit - val - 0.5 * params.slippage) * 100.0, 2)

    return PortfolioResult(
        name=portfolio_name,
        label=portfolio_label,
        trades=closed_trades,
        open_positions_at_end=open_positions,
        open_unrealized_pnl=round(final_unrealized, 2),
        max_drawdown_mtm=round(max_dd_mtm, 2),
        max_drawdown_realized=round(max_dd_realized, 2),
        sim_start=sim_start_dt,
        sim_end=sim_end_dt,
    )


# ==============================================================================
# 6. REPORTING & CSV EXPORT
# ==============================================================================
def compute_summary_metrics(res: PortfolioResult) -> dict[str, str]:
    trades = res.trades
    n = len(trades)
    months = max(1.0, ((res.sim_end - res.sim_start).days + 1) / 30.4375)
    trades_per_mo = n / months

    wins = sum(1 for t in trades if t.realized_pnl_dollars > 0)
    win_rate = (100.0 * wins / n) if n > 0 else 0.0

    gross_profit = sum(t.realized_pnl_dollars for t in trades if t.realized_pnl_dollars > 0)
    gross_loss = abs(sum(t.realized_pnl_dollars for t in trades if t.realized_pnl_dollars < 0))
    if gross_loss > 0:
        pf_str = f"{gross_profit / gross_loss:.2f}"
    elif gross_profit > 0:
        pf_str = "inf"
    else:
        pf_str = "0.00"

    total_pnl = sum(t.realized_pnl_dollars for t in trades)
    avg_pnl = (total_pnl / n) if n > 0 else 0.0
    avg_hold = (sum(t.hold_days for t in trades) / n) if n > 0 else 0.0

    tp_cnt = sum(1 for t in trades if t.exit_reason == "TAKE_PROFIT")
    sl_cnt = sum(1 for t in trades if t.exit_reason == "STOP_LOSS")
    ts_cnt = sum(1 for t in trades if t.exit_reason == "TIME_STOP")

    bull_cnt = sum(1 for t in trades if t.strategy == "BULL_PUT")
    bear_cnt = sum(1 for t in trades if t.strategy == "BEAR_CALL")

    def _fmt_dollars(val: float) -> str:
        sign = "+" if val > 0 else ("-" if val < 0 else "")
        return f"{sign}${abs(val):,.2f}"

    return {
        "total_trades": f"{n} ({trades_per_mo:.2f}/mo)",
        "leg_mix": f"{bull_cnt} BP / {bear_cnt} BC",
        "win_rate": f"{win_rate:.1f}%",
        "profit_factor": pf_str,
        "total_pnl": _fmt_dollars(total_pnl),
        "avg_pnl": _fmt_dollars(avg_pnl),
        "max_dd_mtm": f"${res.max_drawdown_mtm:,.2f}",
        "max_dd_realized": f"${res.max_drawdown_realized:,.2f}",
        "avg_hold": f"{avg_hold:.1f} days",
        "exits": f"{tp_cnt} / {sl_cnt} / {ts_cnt}",
        "exits_pct": (
            f"{100.0 * tp_cnt / n:.0f}% / {100.0 * sl_cnt / n:.0f}% / {100.0 * ts_cnt / n:.0f}%"
            if n > 0
            else "0% / 0% / 0%"
        ),
        "open_end": f"{len(res.open_positions_at_end)} ({_fmt_dollars(res.open_unrealized_pnl)})",
    }


def format_dollars_signed(val: float) -> str:
    sign = "+" if val > 0 else ("-" if val < 0 else " ")
    return f"{sign}${abs(val):>8,.2f}"


def print_backtest_report(
    bull_res: PortfolioResult,
    bear_res: PortfolioResult,
    comb_res: PortfolioResult,
    params: argparse.Namespace,
    output_csv: Path,
) -> None:
    m_bull = compute_summary_metrics(bull_res)
    m_bear = compute_summary_metrics(bear_res)
    m_comb = compute_summary_metrics(comb_res)

    line = "=" * 98
    sep = "-" * 98
    print(f"\n{line}")
    print("  10-YEAR SYNTHETIC MECHANICAL BACKTEST REPORT (NO AI / NEWS VETO)")
    print(line)
    print(
        f"  Window: {comb_res.sim_start.isoformat()} -> {comb_res.sim_end.isoformat()}  |  "
        f"Universe: {len(config.ALL_TICKERS)} ETFs ({len(config.WATCHLIST_BY_SECTOR)} sectors)"
    )
    print(
        f"  Entry : Bull RSI <= {params.rsi_bull:.1f} (Spot >= SMA200 + {params.sma_atr_buffer:.2f}*ATR14, rising SMA200) | "
        f"Bear RSI >= {params.rsi_bear:.1f} (Spot <= SMA200 - {params.sma_atr_buffer:.2f}*ATR14, falling SMA200)"
    )
    print(
        f"  Chain : DTE {config.TARGET_DTE_MIN}-{config.TARGET_DTE_MAX} (target 37) | "
        f"Delta ±{params.target_delta:.2f} ± {params.delta_tol:.2f} | "
        f"IVR >= {params.min_ivr:.1f} | Width ${config.SPREAD_WIDTH_MIN:.0f}-${config.SPREAD_WIDTH_MAX:.0f} | "
        f"Credit >= {params.min_credit_pct:.0%} | Max Risk <= ${params.max_risk:.0f}"
    )
    print(
        f"  Model : Black-Scholes (r={params.risk_free_rate:.2%}, 20d HV, Put Skew={params.put_skew:.2f}x, "
        f"Call Skew={params.call_skew:.2f}x) | Slippage: ${params.slippage:.2f}/sh (${params.slippage * 100:.2f}/spread RT)"
    )
    print(
        f"  Exits : TP {params.tp_pct:.0%} credit | SL {params.sl_mult:.1f}x credit "
        f"(BP {params.sl_confirm_days}d / BC {params.bear_sl_confirm_days}d confirm) | Time Stop <= {params.time_stop_dte} DTE | "
        f"Caps: {params.max_open} open, {params.max_per_corr}/corr, {params.max_per_day}/day"
    )
    print(sep)
    print(f"  {'Metric':<34s} | {'Bull Put Only':>18s} | {'Bear Call Only':>18s} | {'Combined':>18s}")
    print(sep)

    rows = [
        ("Total trades (avg/month)", "total_trades"),
        ("Strategy split (BP / BC)", "leg_mix"),
        ("Win rate (%)", "win_rate"),
        ("Profit factor", "profit_factor"),
        ("Total realized P&L ($)", "total_pnl"),
        ("Avg P&L per trade ($)", "avg_pnl"),
        ("Max drawdown - daily MTM ($)", "max_dd_mtm"),
        ("Max drawdown - realized ($)", "max_dd_realized"),
        ("Avg hold time (days)", "avg_hold"),
        ("Exits: TP / SL / Time Stop (#)", "exits"),
        ("Exits: TP / SL / Time Stop (%)", "exits_pct"),
        ("Open at end (unrealized MTM)", "open_end"),
    ]
    for title, key in rows:
        print(f"  {title:<34s} | {m_bull[key]:>18s} | {m_bear[key]:>18s} | {m_comb[key]:>18s}")

    print(sep)
    print("  YEARLY TRADE COUNT & REALIZED P&L BREAKDOWN (BY EXIT YEAR)")
    print(sep)
    print(
        f"  {'Year':<6s} | {'Bull Put Only':>26s} | {'Bear Call Only':>26s} | {'Combined':>28s}"
    )
    print(
        f"  {'':<6s} | {'Trades':>8s}   {'Realized P&L':>15s} | {'Trades':>8s}   {'Realized P&L':>15s} | "
        f"{'Trades (BP/BC)':>12s} {'Realized P&L':>15s}"
    )
    print(sep)

    start_yr = comb_res.sim_start.year
    end_yr = comb_res.sim_end.year

    def _by_year(trades: list[ClosedTrade]) -> dict[int, list[ClosedTrade]]:
        grouped: dict[int, list[ClosedTrade]] = {}
        for t in trades:
            yr = int(t.exit_date[:4])
            grouped.setdefault(yr, []).append(t)
        return grouped

    yb = _by_year(bull_res.trades)
    yc = _by_year(bear_res.trades)
    ym = _by_year(comb_res.trades)

    for yr in range(start_yr, end_yr + 1):
        bt = yb.get(yr, [])
        ct = yc.get(yr, [])
        mt = ym.get(yr, [])
        b_pnl = sum(t.realized_pnl_dollars for t in bt)
        c_pnl = sum(t.realized_pnl_dollars for t in ct)
        m_pnl = sum(t.realized_pnl_dollars for t in mt)
        m_bp = sum(1 for t in mt if t.strategy == "BULL_PUT")
        m_bc = sum(1 for t in mt if t.strategy == "BEAR_CALL")
        mix_label = f"{len(mt):>3d} ({m_bp:>2d}/{m_bc:<2d})"
        print(
            f"  {yr:<6d} | {len(bt):>8d}   {format_dollars_signed(b_pnl):>15s} | "
            f"{len(ct):>8d}   {format_dollars_signed(c_pnl):>15s} | "
            f"{mix_label:>12s} {format_dollars_signed(m_pnl):>15s}"
        )

    tot_b = sum(t.realized_pnl_dollars for t in bull_res.trades)
    tot_c = sum(t.realized_pnl_dollars for t in bear_res.trades)
    tot_m = sum(t.realized_pnl_dollars for t in comb_res.trades)
    tot_m_bp = sum(1 for t in comb_res.trades if t.strategy == "BULL_PUT")
    tot_m_bc = sum(1 for t in comb_res.trades if t.strategy == "BEAR_CALL")
    tot_mix = f"{len(comb_res.trades):>3d} ({tot_m_bp}/{tot_m_bc})"
    print(sep)
    print(
        f"  {'TOTAL':<6s} | {len(bull_res.trades):>8d}   {format_dollars_signed(tot_b):>15s} | "
        f"{len(bear_res.trades):>8d}   {format_dollars_signed(tot_c):>15s} | "
        f"{tot_mix:>12s} {format_dollars_signed(tot_m):>15s}"
    )
    print(line)
    print(f"  Trade log saved to: {output_csv}")
    print(
        "  Re-run with custom parameters:\n"
        f"    ./venv/bin/python backtest.py "
        f"--rsi-bull {params.rsi_bull:.1f} "
        f"--rsi-bear {params.rsi_bear:.1f} "
        f"--min-ivr {params.min_ivr:.1f} "
        f"--slippage {params.slippage:.2f} "
        f"--put-skew {params.put_skew:.2f} "
        f"--sl-confirm-days {params.sl_confirm_days}"
    )
    print(f"{line}\n")


def save_trades_csv(results: list[PortfolioResult], output_csv: Path) -> None:
    fieldnames = [
        "portfolio",
        "trade_id",
        "strategy",
        "symbol",
        "sector",
        "correlation_group",
        "entry_date",
        "exit_date",
        "expiration",
        "hold_days",
        "entry_dte",
        "exit_dte",
        "entry_spot",
        "exit_spot",
        "entry_sma200",
        "entry_atr14",
        "entry_rsi",
        "entry_hv20",
        "exit_hv20",
        "entry_ivr",
        "short_strike",
        "long_strike",
        "spread_width",
        "short_delta",
        "entry_credit",
        "exit_debit",
        "slippage_per_share",
        "gross_pnl_dollars",
        "realized_pnl_dollars",
        "max_risk_dollars",
        "exit_reason",
    ]
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for res in results:
            for t in res.trades:
                writer.writerow(
                    {
                        "portfolio": t.portfolio,
                        "trade_id": t.trade_id,
                        "strategy": t.strategy,
                        "symbol": t.symbol,
                        "sector": t.sector,
                        "correlation_group": t.correlation_group,
                        "entry_date": t.entry_date,
                        "exit_date": t.exit_date,
                        "expiration": t.expiration,
                        "hold_days": t.hold_days,
                        "entry_dte": t.entry_dte,
                        "exit_dte": t.exit_dte,
                        "entry_spot": f"{t.entry_spot:.2f}",
                        "exit_spot": f"{t.exit_spot:.2f}",
                        "entry_sma200": f"{t.entry_sma200:.2f}",
                        "entry_atr14": f"{t.entry_atr14:.2f}",
                        "entry_rsi": f"{t.entry_rsi:.2f}",
                        "entry_hv20": f"{t.entry_hv20:.4f}",
                        "exit_hv20": f"{t.exit_hv20:.4f}",
                        "entry_ivr": f"{t.entry_ivr:.1f}",
                        "short_strike": f"{t.short_strike:.2f}",
                        "long_strike": f"{t.long_strike:.2f}",
                        "spread_width": f"{t.spread_width:.2f}",
                        "short_delta": f"{t.short_delta:.4f}",
                        "entry_credit": f"{t.entry_credit:.2f}",
                        "exit_debit": f"{t.exit_debit:.2f}",
                        "slippage_per_share": f"{t.slippage_per_share:.2f}",
                        "gross_pnl_dollars": f"{t.gross_pnl_dollars:.2f}",
                        "realized_pnl_dollars": f"{t.realized_pnl_dollars:.2f}",
                        "max_risk_dollars": f"{t.max_risk_dollars:.2f}",
                        "exit_reason": t.exit_reason,
                    }
                )


# ==============================================================================
# 7. CLI ENTRYPOINT
# ==============================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="10-Year Synthetic Mechanical Credit-Spread Backtester (2016-2026)"
    )
    parser.add_argument("--start-date", default="2016-01-01", help="Simulation start date YYYY-MM-DD (default: 2016-01-01)")
    parser.add_argument("--end-date", default="2026-12-31", help="Simulation end date YYYY-MM-DD (default: 2026-12-31)")
    parser.add_argument("--rsi-bull", type=float, default=config.RSI_OVERSOLD_THRESHOLD, help="Max RSI for Bull Put entries")
    parser.add_argument("--rsi-bear", type=float, default=config.BEAR_CALL_RSI_OVERBOUGHT, help="Min RSI for Bear Call entries")
    parser.add_argument("--min-ivr", type=float, default=config.MIN_IV_RANK, help="Min 252-day HV percentile (0-100)")
    parser.add_argument("--sma-atr-buffer", type=float, default=config.SMA200_ATR_BUFFER_MULT, help="ATR14 multiple buffer around SMA200")
    parser.add_argument("--sma-slope-days", type=int, default=config.SMA200_SLOPE_LOOKBACK, help="Lookback trading days for SMA200 slope")
    parser.add_argument("--target-delta", type=float, default=abs(config.TARGET_SHORT_DELTA), help="Target absolute short delta (default: 0.25)")
    parser.add_argument("--delta-tol", type=float, default=config.DELTA_TOLERANCE, help="Short delta tolerance (default: 0.06)")
    parser.add_argument("--min-credit-pct", type=float, default=config.MIN_CREDIT_PCT_OF_WIDTH, help="Min credit as fraction of spread width")
    parser.add_argument("--max-risk", type=float, default=config.MAX_RISK_PER_TRADE, help="Max dollar risk per 1-lot spread")
    parser.add_argument("--max-open", type=int, default=config.MAX_OPEN_POSITIONS, help="Max concurrent open spreads")
    parser.add_argument("--max-per-corr", type=int, default=config.MAX_OPEN_PER_CORRELATION_GROUP, help="Max open spreads per correlation group")
    parser.add_argument("--max-per-day", type=int, default=config.MAX_NEW_ENTRIES_PER_DAY, help="Max new spread entries per day")
    parser.add_argument("--tp-pct", type=float, default=config.TAKE_PROFIT_PCT, help="Take-profit fraction of initial credit (0.50 = 50%%)")
    parser.add_argument("--sl-mult", type=float, default=config.STOP_LOSS_MULTIPLE, help="Stop-loss spread multiple of initial credit (2.0 = 2.0x)")
    parser.add_argument("--sl-confirm-days", type=int, default=config.STOP_LOSS_CONFIRM_SCANS, help="Bull Put consecutive daily closes >= SL required to exit")
    parser.add_argument(
        "--bear-sl-confirm-days",
        type=int,
        default=getattr(config, "BEAR_CALL_STOP_LOSS_CONFIRM_SCANS", 1),
        help="Bear Call consecutive daily closes >= SL required to exit (default: 1)",
    )
    parser.add_argument("--time-stop-dte", type=int, default=config.TIME_STOP_DTE, help="Close remaining spreads when calendar DTE <= this threshold")
    parser.add_argument("--risk-free-rate", type=float, default=0.04, help="Annualized risk-free rate r for Black-Scholes (default: 0.04)")
    parser.add_argument("--put-skew", type=float, default=1.10, help="Volatility skew multiplier applied to 20d HV for OTM puts (default: 1.10)")
    parser.add_argument("--call-skew", type=float, default=1.00, help="Volatility skew multiplier applied to 20d HV for OTM calls (default: 1.00)")
    parser.add_argument("--slippage", type=float, default=0.05, help="Round-trip slippage penalty per share ($0.05 = $5.00 per 1-lot spread)")
    parser.add_argument("--cache-dir", default=".backtest_cache", help="Directory for cached daily OHLCV CSVs")
    parser.add_argument("--output-csv", default="backtest_trades.csv", help="Output CSV path for full trade-by-trade log")
    parser.add_argument("--refresh-cache", action="store_true", help="Force re-fetching daily bars from Tradier API")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    params = parse_args(argv)
    repo_root = Path(__file__).resolve().parent
    cache_dir = Path(params.cache_dir) if os.path.isabs(params.cache_dir) else (repo_root / params.cache_dir)
    output_csv = Path(params.output_csv) if os.path.isabs(params.output_csv) else (repo_root / params.output_csv)

    start_dt = date.fromisoformat(params.start_date)
    end_dt = date.fromisoformat(params.end_date)
    if end_dt < start_dt:
        raise ValueError(f"--end-date ({params.end_date}) must be >= --start-date ({params.start_date}).")

    t0 = time.perf_counter()
    fetch_symbols = list(dict.fromkeys(list(config.ALL_TICKERS) + ["SPY", "QQQ"]))
    histories = load_or_fetch_histories(
        symbols=fetch_symbols,
        cache_dir=cache_dir,
        start_date=start_dt,
        refresh_cache=params.refresh_cache,
    )

    trading_dates, feature_map = build_daily_feature_map(
        histories=histories,
        sim_start_str=start_dt.isoformat(),
        sim_end_str=end_dt.isoformat(),
        sma_slope_days=params.sma_slope_days,
        sma_atr_buffer=params.sma_atr_buffer,
        rsi_bull=params.rsi_bull,
        rsi_bear=params.rsi_bear,
    )
    if not trading_dates:
        raise RuntimeError(f"No trading dates found in [{params.start_date}, {params.end_date}].")

    bull_res = run_portfolio_simulation(
        portfolio_name="BULL_PUT_ONLY",
        portfolio_label="Bull Put Only",
        allow_bull_put=True,
        allow_bear_call=False,
        trading_dates=trading_dates,
        feature_map=feature_map,
        params=params,
    )
    bear_res = run_portfolio_simulation(
        portfolio_name="BEAR_CALL_ONLY",
        portfolio_label="Bear Call Only",
        allow_bull_put=False,
        allow_bear_call=True,
        trading_dates=trading_dates,
        feature_map=feature_map,
        params=params,
    )
    comb_res = run_portfolio_simulation(
        portfolio_name="COMBINED",
        portfolio_label="Combined",
        allow_bull_put=True,
        allow_bear_call=True,
        trading_dates=trading_dates,
        feature_map=feature_map,
        params=params,
    )

    save_trades_csv([bull_res, bear_res, comb_res], output_csv)
    print_backtest_report(bull_res, bear_res, comb_res, params, output_csv)
    elapsed = time.perf_counter() - t0
    print(f"Completed in {elapsed:.2f}s across {len(trading_dates):,d} trading sessions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
