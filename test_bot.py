# test_bot.py
import importlib
import os
import tempfile
import unittest
from datetime import timedelta
from unittest.mock import MagicMock, patch

import pandas as pd

import bot
import config


class TestEnvironmentGuardrails(unittest.TestCase):
    def tearDown(self):
        # Reload config cleanly with original environment after each test
        importlib.reload(config)

    def test_max_spread_bid_ask_prod_vs_sandbox(self):
        with patch.dict(os.environ, {"TRADIER_ENV": "prod"}):
            importlib.reload(config)
            self.assertFalse(config.IS_SANDBOX)
            self.assertFalse(config.ENABLE_LIVE_BEAR_CALLS)
            self.assertEqual(config.MAX_SPREAD_BID_ASK, 0.25)
            self.assertEqual(config.MAX_SLIPPAGE_FROM_MID, 0.06)
            self.assertEqual(config.WALK_STEP_DOLLARS, 0.01)
            self.assertEqual(config.TRADIER_BASE_URL, "https://api.tradier.com/v1")

        with patch.dict(os.environ, {"TRADIER_ENV": "sandbox"}):
            importlib.reload(config)
            self.assertTrue(config.IS_SANDBOX)
            self.assertTrue(config.ENABLE_LIVE_BEAR_CALLS)
            self.assertEqual(config.MAX_SPREAD_BID_ASK, 1.25)
            self.assertEqual(config.MAX_SLIPPAGE_FROM_MID, 0.25)
            self.assertEqual(config.WALK_STEP_DOLLARS, 0.02)
            self.assertEqual(config.TRADIER_BASE_URL, "https://sandbox.tradier.com/v1")

    def test_startup_guardrail_fails_fast_in_prod_with_sandbox_threshold(self):
        with patch.dict(os.environ, {"TRADIER_ENV": "prod"}):
            with patch.object(config, "MAX_SPREAD_BID_ASK", 1.25), patch.object(config, "MAX_SLIPPAGE_FROM_MID", 0.06):
                with self.assertRaises(RuntimeError):
                    bot.validate_environment_guardrails()
            with patch.object(config, "MAX_SPREAD_BID_ASK", 0.25), patch.object(config, "MAX_SLIPPAGE_FROM_MID", 0.25):
                with self.assertRaises(RuntimeError):
                    bot.validate_environment_guardrails()

    def test_startup_guardrail_passes_in_prod_with_prod_threshold(self):
        with patch.dict(os.environ, {"TRADIER_ENV": "prod"}):
            with patch.object(config, "MAX_SPREAD_BID_ASK", 0.25), patch.object(config, "MAX_SLIPPAGE_FROM_MID", 0.06):
                bot.validate_environment_guardrails()


class TestHybridMarketDataAndAsList(unittest.TestCase):
    def test_as_list_helper(self):
        self.assertEqual(bot._as_list(None), [])
        self.assertEqual(bot._as_list([1, 2]), [1, 2])
        self.assertEqual(bot._as_list({"a": 1}), [{"a": 1}])
        self.assertEqual(bot._as_list("2027-01-15"), ["2027-01-15"])

    def test_hybrid_market_data_routing(self):
        env = {
            "TRADIER_ENV": "sandbox",
            "TRADIER_ACCESS_TOKEN": "sandbox_tok",
            "TRADIER_ACCOUNT_ID": "VA123",
            "TRADIER_DATA_BASE_URL": "https://api.tradier.com/v1",
            "TRADIER_DATA_TOKEN": "prod_data_tok",
        }
        with patch.dict(os.environ, env, clear=False):
            client = bot.TradierClient()
            self.assertTrue(client.hybrid_data_enabled)
            self.assertEqual(client.base_url, "https://sandbox.tradier.com/v1")
            self.assertEqual(client.data_base_url, "https://api.tradier.com/v1")

            mock_resp = MagicMock()
            mock_resp.json.return_value = {"quotes": {"quote": {"symbol": "XLF", "last": 50.0}}}
            with patch("bot.requests.get", return_value=mock_resp) as mock_get:
                quotes = client.get_quotes(["XLF"])
                self.assertIn("XLF", quotes)
                url = mock_get.call_args[0][0]
                headers = mock_get.call_args[1]["headers"]
                self.assertTrue(url.startswith("https://api.tradier.com/v1/markets/quotes"))
                self.assertEqual(headers["Authorization"], "Bearer prod_data_tok")

            mock_bal = MagicMock()
            mock_bal.json.return_value = {"balances": {"total_equity": 5000.0}}
            with patch("bot.requests.get", return_value=mock_bal) as mock_get:
                eq = client.get_account_equity()
                self.assertEqual(eq, 5000.0)
                url = mock_get.call_args[0][0]
                headers = mock_get.call_args[1]["headers"]
                self.assertTrue(url.startswith("https://sandbox.tradier.com/v1/accounts/VA123/balances"))
                self.assertEqual(headers["Authorization"], "Bearer sandbox_tok")

    def test_single_element_dict_responses(self):
        client = bot.TradierClient()
        with patch.object(client, "_get", return_value={"expirations": {"date": "2027-01-15"}}):
            self.assertEqual(client.get_expirations("SPY"), ["2027-01-15"])
        with patch.object(client, "_get", return_value={"options": {"option": {"symbol": "SPY270115P00500000"}}}):
            self.assertEqual(len(client.get_option_chain("SPY", "2027-01-15")), 1)


class TestIVRankFailClosed(unittest.TestCase):
    def test_ivr_fallback_returns_zero_when_flat_or_insufficient(self):
        # Constant close prices -> hv_min == hv_max == 0.0 -> must fail closed (0.0)
        df_flat = pd.DataFrame({"close": [100.0] * 60})
        self.assertEqual(bot.compute_iv_rank(df_flat, 0.25), 0.0)

        # Too few rows for 20-day rolling HV -> empty hv_valid -> 0.0
        df_short = pd.DataFrame({"close": [100.0, 101.0, 102.0]})
        self.assertEqual(bot.compute_iv_rank(df_short, 0.25), 0.0)


class TestMidPriceStopLossAndConfirmation(unittest.TestCase):
    def _make_bot_with_position(self, entry_credit=0.60):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        db_path = os.path.join(tmpdir.name, "test.db")
        journal_path = os.path.join(tmpdir.name, "journal.csv")

        p_journal = patch.object(bot, "JOURNAL_FILE", journal_path)
        p_journal.start()
        self.addCleanup(p_journal.stop)

        b = bot.BullPutBot.__new__(bot.BullPutBot)
        b.db = bot.StateDB(db_path=db_path)
        b.tradier = MagicMock()
        b.ai = MagicMock()
        b.scan_count = 0
        b.history_cache = {}
        b.stop_breach_counts = {}

        exp_str = (bot.today_et() + timedelta(days=35)).strftime("%Y-%m-%d")
        b.db.add_spread({
            "symbol": "XLV",
            "sector": "Rates_Defensive",
            "expiration": exp_str,
            "short_symbol": "XLV270122P00140000",
            "long_symbol": "XLV270122P00135000",
            "spread_width": 5.0,
            "quantity": 1,
            "entry_credit": entry_credit,
            "tp_order_id": "TP1",
            "opened_at": "2026-12-16T10:05:00-05:00",
            "entry_rsi": 35.0,
            "entry_ivr": 55.0,
            "ai_notes": "ok",
        })
        b.tradier.get_order_status.return_value = {"status": "open", "avg_fill_price": 0.0}
        return b

    def test_wide_ask_does_not_trigger_when_mid_below_stop(self):
        b = self._make_bot_with_position(entry_credit=0.60)  # stop_trigger = 1.20
        # close_ask = 2.00 - 0.50 = 1.50 (>= 1.20), close_bid = 1.40 - 0.90 = 0.50 -> close_mid = 1.00 (< 1.20)
        b.tradier.get_quotes.return_value = {
            "XLV270122P00140000": {"bid": 1.40, "ask": 2.00},
            "XLV270122P00135000": {"bid": 0.50, "ask": 0.90},
        }
        b.walk_and_close_spread = MagicMock()
        b.manage_exits()
        b.manage_exits()
        b.walk_and_close_spread.assert_not_called()
        self.assertEqual(b.stop_breach_counts, {})

    def test_two_scan_confirmation_and_recovery_reset(self):
        b = self._make_bot_with_position(entry_credit=0.60)  # stop_trigger = 1.20
        breach_quotes = {
            # close_ask = 2.30 - 0.80 = 1.50, close_bid = 2.10 - 1.00 = 1.10 -> close_mid = 1.30 (>= 1.20)
            "XLV270122P00140000": {"bid": 2.10, "ask": 2.30},
            "XLV270122P00135000": {"bid": 0.80, "ask": 1.00},
        }
        recover_quotes = {
            # close_ask = 1.80 - 0.80 = 1.00, close_bid = 1.60 - 1.00 = 0.60 -> close_mid = 0.80 (< 1.20)
            "XLV270122P00140000": {"bid": 1.60, "ask": 1.80},
            "XLV270122P00135000": {"bid": 0.80, "ask": 1.00},
        }
        b._cancel_and_verify = MagicMock(return_value=("canceled", 0.0))
        b.walk_and_close_spread = MagicMock(return_value=1.32)

        # Scan 1: breach 1/2 -> must NOT close yet
        b.tradier.get_quotes.return_value = breach_quotes
        b.manage_exits()
        b.walk_and_close_spread.assert_not_called()
        self.assertEqual(b.stop_breach_counts.get("XLV"), 1)

        # Scan 2: mid recovers -> counter resets to 0
        b.tradier.get_quotes.return_value = recover_quotes
        b.manage_exits()
        b.walk_and_close_spread.assert_not_called()
        self.assertNotIn("XLV", b.stop_breach_counts)

        # Scan 3: breach 1/2 again -> still no close
        b.tradier.get_quotes.return_value = breach_quotes
        b.manage_exits()
        b.walk_and_close_spread.assert_not_called()
        self.assertEqual(b.stop_breach_counts.get("XLV"), 1)

        # Scan 4: breach 2/2 -> confirmed, calls walk_and_close_spread with close_mid=1.30, close_ask=1.50
        b.manage_exits()
        b.walk_and_close_spread.assert_called_once()
        args, kwargs = b.walk_and_close_spread.call_args
        self.assertAlmostEqual(args[1], 1.30, places=2)
        self.assertAlmostEqual(kwargs["close_ask"], 1.50, places=2)
        self.assertEqual(b.db.get_active_spreads(), [])
        self.assertNotIn("XLV", b.stop_breach_counts)

    def test_walk_and_close_starts_at_mid(self):
        b = self._make_bot_with_position(entry_credit=0.60)
        pos = b.db.get_active_spreads()[0]
        b.tradier.place_multileg_order.return_value = "ORD99"
        b._walk_limit_order = MagicMock(return_value=1.32)

        fill = b.walk_and_close_spread(pos, close_mid=1.30, close_ask=1.50)
        self.assertEqual(fill, 1.32)
        # Submitted limit price should start at mid (1.30), not ask (1.50)
        submit_kwargs = b.tradier.place_multileg_order.call_args[1]
        self.assertAlmostEqual(submit_kwargs["limit_price"], 1.30, places=2)


class TestPromptsAlignment(unittest.TestCase):
    def test_review_trade_setup_prompt_synced_and_no_19pct(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        db = bot.StateDB(db_path=os.path.join(tmpdir.name, "t.db"))

        analyst = bot.GeminiRiskAnalyst.__new__(bot.GeminiRiskAnalyst)
        analyst.db = db
        analyst.model = "gemini-test"
        analyst.gemini = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = '{"approve": true, "reason": "ok"}'
        analyst.gemini.models.generate_content.return_value = mock_resp

        candidate = {
            "symbol": "SPY",
            "expiration": "2027-01-15",
            "short_put": {"strike": 550.0, "greeks": {"delta": -0.25}},
            "long_put": {"strike": 545.0},
            "spread_width": 5.0,
            "mid_credit": 0.80,
            "ivr": 55.0,
        }
        approved, _ = analyst.review_trade_setup(candidate, spot=580.0, sma_200=540.0, rsi=34.0)
        self.assertTrue(approved)
        prompt = analyst.gemini.models.generate_content.call_args[1]["contents"]
        self.assertNotIn("19%", prompt)
        self.assertIn("15% of width", prompt)
        self.assertIn("17.6% return on risk", prompt)

    def test_news_prompts_include_today_et(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        db = bot.StateDB(db_path=os.path.join(tmpdir.name, "t2.db"))

        analyst = bot.GeminiRiskAnalyst.__new__(bot.GeminiRiskAnalyst)
        analyst.db = db
        analyst.news_key = "k"
        analyst.model = "gemini-test"
        analyst.gemini = MagicMock()

        macro_resp = MagicMock()
        macro_resp.text = '{"systemic_halt": false, "stressed_sectors": [], "summary": "calm"}'
        veto_resp = MagicMock()
        veto_resp.text = '{"veto": false, "reason": "calm"}'
        analyst.gemini.models.generate_content.side_effect = [macro_resp, veto_resp]

        with patch.object(analyst, "_query_freenews", return_value=(True, [("Headline", "- Headline")], "OK")):
            with patch("bot.time.sleep"):
                veto, _ = analyst.should_veto_news("XLF", "Cyclicals_Value")
        self.assertFalse(veto)

        today_iso = bot.today_et().isoformat()
        calls = analyst.gemini.models.generate_content.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertIn(today_iso, calls[0][1]["contents"])
        self.assertIn(today_iso, calls[1][1]["contents"])


class TestTier2EntryCorrelationAndCooldown(unittest.TestCase):
    def _make_history_df(self, closes, atr_range=2.0):
        return pd.DataFrame({
            "open": closes,
            "high": [c + atr_range / 2.0 for c in closes],
            "low": [c - atr_range / 2.0 for c in closes],
            "close": closes,
            "volume": [1_000_000] * len(closes),
        })

    def _make_bot(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        db_path = os.path.join(tmpdir.name, "tier2.db")
        journal_path = os.path.join(tmpdir.name, "journal.csv")

        p_journal = patch.object(bot, "JOURNAL_FILE", journal_path)
        p_journal.start()
        self.addCleanup(p_journal.stop)

        b = bot.BullPutBot.__new__(bot.BullPutBot)
        b.db = bot.StateDB(db_path=db_path)
        b.tradier = MagicMock()
        b.ai = MagicMock()
        b.scan_count = 0
        b.history_cache = {}
        b.stop_breach_counts = {}
        b.market_circuit_breaker_tripped = MagicMock(return_value=False)
        return b

    def test_spot_too_close_to_sma200_skipped(self):
        b = self._make_bot()
        # Rising 200-day series around 100, recent sharp dip so RSI <= 38, ATR14 = 2.0 -> buffer = 1.0
        closes = [95.0 + 0.05 * i for i in range(195)] + [104.0, 103.0, 102.0, 101.0, 100.5, 100.2, 100.1, 100.0, 99.9, 99.8]
        df = self._make_history_df(closes, atr_range=2.0)
        sma_200 = float(pd.Series(closes[-199:] + [100.3]).mean())
        # Place spot just $0.10 above SMA200 (< SMA200 + 0.5 * 2.0 = SMA200 + 1.0)
        spot = round(sma_200 + 0.10, 2)

        b.tradier.get_quotes.return_value = {"XLF": {"last": spot}}
        b.get_daily_history = MagicMock(return_value=df)
        b.select_bull_put_spread = MagicMock()

        with patch.object(config, "ALL_TICKERS", ["XLF"]):
            b.scan_for_entries()

        b.select_bull_put_spread.assert_not_called()

    def test_short_strike_above_sma200_filtered_out(self):
        b = self._make_bot()
        exp_str = (bot.today_et() + timedelta(days=37)).strftime("%Y-%m-%d")
        b.tradier.get_expirations.return_value = [exp_str]
        # Construct history with varying volatility regimes so IVR passes (>= 45)
        closes = [100.0 + (0.5 if i % 2 == 0 else -0.5) for i in range(120)] + [
            100.0 + (2.5 if i % 2 == 0 else -2.5) for i in range(100)
        ]
        df = self._make_history_df(closes, atr_range=1.0)

        # Only short put in delta range has strike 105.0 > SMA200 (102.0) -> must be skipped by strike <= SMA200
        b.tradier.get_option_chain.return_value = [
            {
                "symbol": "XLF270122P00105000",
                "option_type": "put",
                "strike": 105.0,
                "bid": 1.20,
                "ask": 1.30,
                "greeks": {"delta": -0.25, "mid_iv": 0.90},
            },
            {
                "symbol": "XLF270122P00100000",
                "option_type": "put",
                "strike": 100.0,
                "bid": 0.30,
                "ask": 0.40,
                "greeks": {"delta": -0.10, "mid_iv": 0.90},
            },
        ]
        with patch.object(config, "REQUIRE_SHORT_BELOW_SMA200", True), self.assertLogs("BullPutBot", level="INFO") as cm:
            res = b.select_bull_put_spread("XLF", spot_price=108.0, df_hist=df, sma_200=102.0)
        self.assertIsNone(res)
        self.assertTrue(any("strike <= SMA200" in line for line in cm.output))

    def test_xlk_blocked_when_smh_open_in_us_tech_growth(self):
        b = self._make_bot()
        # SMH is already open (from yesterday so daily entry cap isn't hit)
        b.db.add_spread({
            "symbol": "SMH",
            "sector": "Semiconductors",
            "expiration": "2027-01-22",
            "short_symbol": "SMH270122P00220000",
            "long_symbol": "SMH270122P00217000",
            "spread_width": 3.0,
            "quantity": 1,
            "entry_credit": 0.70,
            "tp_order_id": "TP_SMH",
            "opened_at": "2026-12-10T10:15:00-05:00",
            "entry_rsi": 35.0,
            "entry_ivr": 55.0,
            "ai_notes": "ok",
        })
        b.tradier.get_quotes.return_value = {"XLK": {"last": 230.0}}
        b.get_daily_history = MagicMock()
        b.select_bull_put_spread = MagicMock()

        with patch.object(config, "ALL_TICKERS", ["XLK"]):
            b.scan_for_entries()

        # XLK belongs to US_Tech_Growth (same correlation group as SMH), so it must be blocked before history/chain calls
        b.get_daily_history.assert_not_called()
        b.select_bull_put_spread.assert_not_called()

    def test_freenews_error_cooldown_prevents_repeated_calls(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)

        # Production: strictly fail-closed + 15-min cooldown
        db_prod = bot.StateDB(db_path=os.path.join(tmpdir.name, "cool_prod.db"))
        analyst_prod = bot.GeminiRiskAnalyst.__new__(bot.GeminiRiskAnalyst)
        analyst_prod.db = db_prod
        analyst_prod.news_key = "k"
        analyst_prod.model = "gemini-test"
        analyst_prod.gemini = MagicMock()

        mock_query_prod = MagicMock(return_value=(False, [], "FREENEWS RATE LIMIT HIT (429)"))
        with patch.object(config, "IS_SANDBOX", False), patch.object(analyst_prod, "_query_freenews", mock_query_prod):
            d1 = analyst_prod.get_macro_risk_digest()
            self.assertTrue(d1.systemic_halt)
            self.assertEqual(mock_query_prod.call_count, 1)

            # Second call within 15-min cooldown must fail closed from cache without hitting FreeNewsAPI again
            d2 = analyst_prod.get_macro_risk_digest()
            self.assertTrue(d2.systemic_halt)
            self.assertIn("cooldown", d2.summary)
            self.assertEqual(mock_query_prod.call_count, 1)

        # Sandbox: fail-open neutral digest + cooldown (no repeated API hammering)
        db_sbx = bot.StateDB(db_path=os.path.join(tmpdir.name, "cool_sbx.db"))
        analyst_sbx = bot.GeminiRiskAnalyst.__new__(bot.GeminiRiskAnalyst)
        analyst_sbx.db = db_sbx
        analyst_sbx.news_key = "k"
        analyst_sbx.model = "gemini-test"
        analyst_sbx.gemini = MagicMock()

        mock_query_sbx = MagicMock(return_value=(False, [], "FREENEWS RATE LIMIT HIT (429)"))
        with patch.object(config, "IS_SANDBOX", True), patch.object(analyst_sbx, "_query_freenews", mock_query_sbx):
            s1 = analyst_sbx.get_macro_risk_digest()
            self.assertFalse(s1.systemic_halt)
            self.assertEqual(s1.stressed_sectors, [])
            self.assertEqual(mock_query_sbx.call_count, 1)

            s2 = analyst_sbx.get_macro_risk_digest()
            self.assertFalse(s2.systemic_halt)
            self.assertIn("cooldown", s2.summary)
            self.assertEqual(mock_query_sbx.call_count, 1)

            # Tier 2 in Sandbox also fails open on FreeNewsAPI 429 without caching a full-day veto
            veto, reason = analyst_sbx.should_veto_news("XLP", "Defensive_Equities")
            self.assertFalse(veto)
            self.assertIn("Sandbox fail-open", reason)
            self.assertIsNone(db_sbx.get_cached_veto("XLP"))


class TestDirectionalCircuitBreakerAndFunnel(unittest.TestCase):
    def _make_history_df(self, closes, atr_range=10.0):
        return pd.DataFrame({
            "open": closes,
            "high": [c + atr_range / 2.0 for c in closes],
            "low": [c - atr_range / 2.0 for c in closes],
            "close": closes,
            "volume": [1_000_000] * len(closes),
        })

    def _make_bot(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        db_path = os.path.join(tmpdir.name, "cb.db")
        journal_path = os.path.join(tmpdir.name, "journal.csv")

        p_journal = patch.object(bot, "JOURNAL_FILE", journal_path)
        p_journal.start()
        self.addCleanup(p_journal.stop)

        b = bot.BullPutBot.__new__(bot.BullPutBot)
        b.db = bot.StateDB(db_path=db_path)
        b.tradier = MagicMock()
        b.ai = MagicMock()
        b.scan_count = 0
        b.history_cache = {}
        b.stop_breach_counts = {}
        return b

    def test_spy_plus_3pct_rally_does_not_trip_circuit_breaker(self):
        b = self._make_bot()
        # ATR14 = 10.0 -> 1.5x ATR = $15.00. SPY +3% rally (+$21.00 on $700) must NOT trip breaker.
        df_spy = self._make_history_df([700.0] * 30, atr_range=10.0)
        df_qqq = self._make_history_df([650.0] * 30, atr_range=12.0)
        b.tradier.get_quotes.return_value = {
            "SPY": {"last": 721.0, "prevclose": 700.0},
            "QQQ": {"last": 669.5, "prevclose": 650.0},
        }
        b.get_daily_history = MagicMock(side_effect=lambda sym: df_spy if sym == "SPY" else df_qqq)

        self.assertFalse(b.market_circuit_breaker_tripped())

    def test_spy_minus_3pct_selloff_trips_circuit_breaker(self):
        b = self._make_bot()
        # ATR14 = 10.0 -> 1.5x ATR = $15.00. SPY -3% selloff (-$21.00 on $700) MUST trip breaker.
        df_spy = self._make_history_df([700.0] * 30, atr_range=10.0)
        df_qqq = self._make_history_df([650.0] * 30, atr_range=12.0)
        b.tradier.get_quotes.return_value = {
            "SPY": {"last": 679.0, "prevclose": 700.0},
            "QQQ": {"last": 648.0, "prevclose": 650.0},
        }
        b.get_daily_history = MagicMock(side_effect=lambda sym: df_spy if sym == "SPY" else df_qqq)

        with self.assertLogs("BullPutBot", level="WARNING") as cm:
            self.assertTrue(b.market_circuit_breaker_tripped())
        self.assertTrue(any("SPY dropped $21.00" in line for line in cm.output))

    def test_config_tuning_and_preserved_guardrails(self):
        self.assertEqual(config.RSI_OVERSOLD_THRESHOLD, 46.0)
        self.assertEqual(config.MIN_IV_RANK, 20.0)
        self.assertEqual(config.BEAR_CALL_RSI_OVERBOUGHT, 54.0)
        self.assertFalse(config.REQUIRE_SHORT_BELOW_SMA200)
        self.assertEqual(config.MAX_RISK_PER_TRADE, 250.00)
        self.assertEqual(config.MAX_NEW_ENTRIES_PER_DAY, 1)
        self.assertEqual(config.STOP_LOSS_CONFIRM_SCANS, 2)
        self.assertEqual(config.BEAR_CALL_STOP_LOSS_CONFIRM_SCANS, 1)
        self.assertEqual(config.TIME_STOP_DTE, 21)
        self.assertNotIn("QQQ", config.CORRELATION_GROUPS)
        self.assertEqual(config.CORRELATION_GROUPS.get("SMH"), "US_Tech_Growth")

    def test_funnel_summary_logging_reports_all_gates_cleanly(self):
        b = self._make_bot()
        b.market_circuit_breaker_tripped = MagicMock(return_value=False)

        # 1. SPY: below SMA200 (spot 90 vs ~100)
        df_below = self._make_history_df([100.0] * 210, atr_range=1.0)
        # 2. XLC: above SMA200+ATR, but falling SMA200 (early bars high 130, later bars 100, spot 105)
        closes_falling = [130.0] * 10 + [100.0] * 200
        df_falling = self._make_history_df(closes_falling, atr_range=1.0)
        # 3. XLF: rising SMA200, above SMA200+ATR, high RSI (> 46) with realistic alternating moves
        closes_high_rsi = [90.0 + 0.1 * i + (0.3 if i % 2 == 0 else -0.1) for i in range(210)]
        df_high_rsi = self._make_history_df(closes_high_rsi, atr_range=1.0)
        # 4. XLV: rising SMA200, above SMA200+ATR, oversold RSI (<= 46), passes chain -> AI news veto
        closes_oversold = [100.0 + 0.2 * i for i in range(200)] + [142.0, 140.0, 138.0, 136.0, 135.0, 134.0, 133.0, 132.5, 132.0, 131.5]
        df_oversold = self._make_history_df(closes_oversold, atr_range=1.0)

        hist_map = {
            "SPY": df_below,
            "XLC": df_falling,
            "XLF": df_high_rsi,
            "XLV": df_oversold,
        }
        b.get_daily_history = MagicMock(side_effect=lambda sym: hist_map[sym])
        b.tradier.get_quotes.return_value = {
            "SPY": {"last": 90.0},
            "XLC": {"last": 105.0},
            "XLF": {"last": 115.0},
            "XLV": {"last": 131.0},
        }
        fake_candidate = {
            "symbol": "XLV",
            "expiration": "2027-01-22",
            "short_put": {"symbol": "XLV270122P00125000", "strike": 125.0, "greeks": {"delta": -0.25}},
            "long_put": {"symbol": "XLV270122P00122000", "strike": 122.0},
            "spread_width": 3.0,
            "mid_credit": 0.65,
            "ivr": 55.0,
        }
        b.select_bull_put_spread = MagicMock(return_value=fake_candidate)
        b.ai.should_veto_news.return_value = (True, "Macro halt test")

        with (
            patch.object(config, "ALL_TICKERS", ["SPY", "XLC", "XLF", "XLV"]),
            patch.object(config, "ENABLE_LIVE_BEAR_CALLS", False),
            patch.object(config, "BEAR_CALL_SHADOW_ENABLED", False),
            self.assertLogs("BullPutBot", level="INFO") as cm,
        ):
            b.scan_for_entries()

        funnel_lines = [line for line in cm.output if "Heartbeat Scan Funnel" in line]
        self.assertEqual(len(funnel_lines), 1)
        funnel_line = funnel_lines[0]
        self.assertIn("below_sma200=1", funnel_line)
        self.assertIn("falling_sma200=1", funnel_line)
        self.assertIn("rsi_high=1", funnel_line)
        self.assertIn("ivr_low=0", funnel_line)
        self.assertIn("delta_miss=0", funnel_line)
        self.assertIn("credit_low=0", funnel_line)
        self.assertIn("liquidity=0", funnel_line)
        self.assertIn("ai_veto=1", funnel_line)
        self.assertIn("filled=0", funnel_line)

    def test_select_bull_put_spread_populates_option_chain_funnel_gates(self):
        b = self._make_bot()
        exp_str = (bot.today_et() + timedelta(days=37)).strftime("%Y-%m-%d")
        b.tradier.get_expirations.return_value = [exp_str]

        # Varying vol history so hv_min < hv_max
        closes = [100.0 + (0.5 if i % 2 == 0 else -0.5) for i in range(120)] + [
            100.0 + (2.5 if i % 2 == 0 else -2.5) for i in range(100)
        ]
        df = self._make_history_df(closes, atr_range=1.0)
        funnel = {}

        # 1. Low IVR (mid_iv very low) -> ivr_low
        b.tradier.get_option_chain.return_value = [
            {"symbol": "XLF_P1", "option_type": "put", "strike": 100.0, "bid": 1.0, "ask": 1.1, "greeks": {"delta": -0.25, "mid_iv": 0.05}},
        ]
        self.assertIsNone(b.select_bull_put_spread("XLF", 100.0, df, sma_200=95.0, funnel=funnel))

        # 2. Delta miss -> delta_miss
        b.tradier.get_option_chain.return_value = [
            {"symbol": "XLF_P1", "option_type": "put", "strike": 100.0, "bid": 1.0, "ask": 1.1, "greeks": {"delta": -0.50, "mid_iv": 0.90}},
        ]
        self.assertIsNone(b.select_bull_put_spread("XLF", 100.0, df, sma_200=95.0, funnel=funnel))

        # 3. Liquidity fail (spread_ba_width > MAX_SPREAD_BID_ASK) -> liquidity
        b.tradier.get_option_chain.return_value = [
            {"symbol": "XLF_S", "option_type": "put", "strike": 95.0, "bid": 1.00, "ask": 2.50, "greeks": {"delta": -0.25, "mid_iv": 0.90}},
            {"symbol": "XLF_L", "option_type": "put", "strike": 90.0, "bid": 0.10, "ask": 1.00, "greeks": {"delta": -0.10, "mid_iv": 0.90}},
        ]
        self.assertIsNone(b.select_bull_put_spread("XLF", 100.0, df, sma_200=95.0, funnel=funnel))

        # 4. Credit too low (tight bid-ask, mid_credit < 15% of $5 = $0.75) -> credit_low
        b.tradier.get_option_chain.return_value = [
            {"symbol": "XLF_S", "option_type": "put", "strike": 95.0, "bid": 0.50, "ask": 0.60, "greeks": {"delta": -0.25, "mid_iv": 0.90}},
            {"symbol": "XLF_L", "option_type": "put", "strike": 90.0, "bid": 0.10, "ask": 0.20, "greeks": {"delta": -0.10, "mid_iv": 0.90}},
        ]
        self.assertIsNone(b.select_bull_put_spread("XLF", 100.0, df, sma_200=95.0, funnel=funnel))

        formatted = bot.BullPutBot.format_scan_funnel(funnel)
        self.assertIn("ivr_low=1", formatted)
        self.assertIn("delta_miss=1", formatted)
        self.assertIn("liquidity=1", formatted)
        self.assertIn("credit_low=1", formatted)


class TestPhase3UpgradesAndBearCallShadow(unittest.TestCase):
    def _make_history_df(self, closes, atr_range=1.0):
        return pd.DataFrame({
            "open": closes,
            "high": [c + atr_range / 2.0 for c in closes],
            "low": [c - atr_range / 2.0 for c in closes],
            "close": closes,
            "volume": [1_000_000] * len(closes),
        })

    def _make_bot(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        db_path = os.path.join(tmpdir.name, "p3.db")
        journal_path = os.path.join(tmpdir.name, "journal.csv")

        p_journal = patch.object(bot, "JOURNAL_FILE", journal_path)
        p_journal.start()
        self.addCleanup(p_journal.stop)

        b = bot.BullPutBot.__new__(bot.BullPutBot)
        b.db = bot.StateDB(db_path=db_path)
        b.tradier = MagicMock()
        b.ai = MagicMock()
        b.scan_count = 0
        b.history_cache = {}
        b.stop_breach_counts = {}
        b.shadow_logged_today = set()
        return b, journal_path

    def test_ivr_percentile_resistant_to_single_hv_spike(self):
        # 200 calm days (~15% HV) + 25 extreme shock days (~100% HV) + 30 calm days (~15% HV).
        # Under old min/max formula, ATM IV of 0.30 scored ~17 (< 45).
        # Under 252-day HV percentile, ATM IV of 0.30 is above ~80% of days -> IVR >= 70.
        closes = [100.0]
        for i in range(1, 200):
            closes.append(closes[-1] * (1.007 if i % 2 == 0 else 0.993))
        for i in range(25):
            closes.append(closes[-1] * (1.06 if i % 2 == 0 else 0.94))
        for i in range(30):
            closes.append(closes[-1] * (1.007 if i % 2 == 0 else 0.993))
        df = self._make_history_df(closes)
        ivr = bot.compute_iv_rank(df, 0.30)
        self.assertGreaterEqual(ivr, 70.0)

    def test_expanded_watchlist_and_config_integrity(self):
        self.assertEqual(len(config.ALL_TICKERS), 22)
        for pruned in ("XLY", "QQQ", "XLI", "XLU"):
            self.assertNotIn(pruned, config.ALL_TICKERS)
            self.assertNotIn(pruned, config.CORRELATION_GROUPS)
        for cash_cow in ("IWM", "GLD", "TLT", "FXI", "SMH", "GDX"):
            self.assertIn(cash_cow, config.ALL_TICKERS)
        self.assertEqual(config.MIN_IV_RANK, 20.0)
        self.assertTrue(config.BEAR_CALL_SHADOW_ENABLED)
        self.assertEqual(config.BEAR_CALL_RSI_OVERBOUGHT, 54.0)
        self.assertEqual(config.CORRELATION_GROUPS.get("XLC"), "US_Tech_Growth")
        self.assertTrue(set(config.BEAR_CALL_ALLOWED_SYMBOLS).issubset(set(config.ALL_TICKERS)))
        for excluded_bc in ("SMH", "SOXX", "XLK", "XLC"):
            self.assertNotIn(excluded_bc, config.BEAR_CALL_ALLOWED_SYMBOLS)
        for sym in config.ALL_TICKERS:
            self.assertIn(sym, config.TICKER_NEWS_QUERY, f"Missing TICKER_NEWS_QUERY for {sym}")

    def test_stressed_sector_does_not_persist_full_day_ai_veto(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        db = bot.StateDB(db_path=os.path.join(tmpdir.name, "macro.db"))

        analyst = bot.GeminiRiskAnalyst.__new__(bot.GeminiRiskAnalyst)
        analyst.db = db
        analyst.news_key = "k"
        analyst.model = "gemini-test"
        analyst.gemini = MagicMock()

        stressed = bot.MacroRiskDigest(
            systemic_halt=False,
            stressed_sectors=["Semiconductors"],
            summary="Chip headline stress",
        )
        with patch.object(analyst, "get_macro_risk_digest", return_value=stressed):
            veto, reason = analyst.should_veto_news("SMH", "Semiconductors")
        self.assertTrue(veto)
        self.assertIn("Sector stress", reason)
        # Must NOT have persisted a full-day veto in ai_vetoes
        self.assertIsNone(db.get_cached_veto("SMH"))

    def test_review_trade_setup_prompt_no_hardcoded_4pct_cushion(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        db = bot.StateDB(db_path=os.path.join(tmpdir.name, "rev.db"))

        analyst = bot.GeminiRiskAnalyst.__new__(bot.GeminiRiskAnalyst)
        analyst.db = db
        analyst.model = "gemini-test"
        analyst.gemini = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = '{"approve": true, "reason": "ok"}'
        analyst.gemini.models.generate_content.return_value = mock_resp

        candidate = {
            "symbol": "XLF",
            "expiration": "2027-01-22",
            "short_put": {"strike": 53.0, "greeks": {"delta": -0.25}},
            "long_put": {"strike": 50.0},
            "spread_width": 3.0,
            "mid_credit": 0.50,
            "ivr": 55.0,
        }
        approved, _ = analyst.review_trade_setup(candidate, spot=55.0, sma_200=54.0, rsi=39.0)
        self.assertTrue(approved)
        prompt = analyst.gemini.models.generate_content.call_args[1]["contents"]
        self.assertNotIn("(>=4%)", prompt)
        self.assertIn("low-IV ETFs", prompt)
        self.assertIn("15% of width", prompt)

    def test_bear_rally_breaker_blocks_plus_3pct_and_allows_minus_3pct(self):
        b, _ = self._make_bot()
        df_spy = self._make_history_df([700.0] * 30, atr_range=10.0)
        b.get_daily_history = MagicMock(return_value=df_spy)

        # +3% SPY rally (+$21 > 1.5x $10 ATR) trips bear rally breaker
        rally_quotes = {"SPY": {"last": 721.0, "prevclose": 700.0}}
        with self.assertLogs("BullPutBot", level="WARNING") as cm:
            self.assertTrue(b.bear_rally_circuit_breaker_tripped(quotes=rally_quotes))
        self.assertTrue(any("rallied +$21.00" in line for line in cm.output))

        # -3% SPY selloff (-$21) does NOT trip bear rally breaker
        drop_quotes = {"SPY": {"last": 679.0, "prevclose": 700.0}}
        self.assertFalse(b.bear_rally_circuit_breaker_tripped(quotes=drop_quotes))

    def test_bear_call_shadow_mode_logs_deduped_signal_without_orders_or_ai_calls(self):
        b, journal_path = self._make_bot()
        b.market_circuit_breaker_tripped = MagicMock(return_value=False)

        # Construct a confirmed downtrend below SMA200 with falling SMA200 and an overbought bounce (RSI >= 58):
        # 200 days declining from 130 -> 100 (falling SMA200 ~110), then sharp 10-day bounce 90 -> 99 (still < SMA200 - 0.5*ATR)
        closes = [130.0 - 0.2 * i + (0.6 if i % 2 == 0 else -0.6) for i in range(195)] + [
            86.0, 87.5, 89.0, 90.5, 92.0, 93.5, 95.0, 96.5, 98.0, 99.0
        ]
        df_bear = self._make_history_df(closes, atr_range=1.5)
        exp_str = (bot.today_et() + timedelta(days=37)).strftime("%Y-%m-%d")

        b.get_daily_history = MagicMock(return_value=df_bear)
        b.tradier.get_quotes.return_value = {
            "IWM": {"last": 100.0, "prevclose": 99.0},
            "SPY": {"last": 700.0, "prevclose": 700.0},
        }
        b.tradier.get_expirations.return_value = [exp_str]
        b.tradier.get_option_chain.return_value = [
            {"symbol": "IWM270127C00105000", "option_type": "call", "strike": 105.0, "bid": 1.30, "ask": 1.40, "greeks": {"delta": 0.25, "mid_iv": 0.45}},
            {"symbol": "IWM270127C00108000", "option_type": "call", "strike": 108.0, "bid": 0.45, "ask": 0.55, "greeks": {"delta": 0.14, "mid_iv": 0.45}},
        ]

        with (
            patch.object(config, "ALL_TICKERS", ["IWM"]),
            patch.object(config, "ENABLE_LIVE_BEAR_CALLS", False),
            self.assertLogs("BullPutBot", level="INFO") as cm,
        ):
            b.scan_for_entries()
            # Run a second scan to confirm deduplication in trade_journal.csv
            b.scan_for_entries()

        # Verify shadow logging & funnel output
        self.assertTrue(any("[SHADOW BEAR CALL] IWM" in line for line in cm.output))
        self.assertTrue(any("Heartbeat Bear Call Shadow Funnel" in line and "shadow_signals=1" in line for line in cm.output))

        # Strictly log-only guarantees: no orders, no active spreads, no AI/news calls, daily entry count stays 0
        b.tradier.place_multileg_order.assert_not_called()
        b.ai.should_veto_news.assert_not_called()
        b.ai.review_trade_setup.assert_not_called()
        self.assertEqual(b.db.get_active_spreads(), [])
        self.assertEqual(b.db.count_entries_today(), 0)

        # Journal has exactly 1 deduplicated SHADOW_BEAR_CALL entry
        with open(journal_path, "r") as f:
            rows = [line for line in f.read().splitlines() if "SHADOW_BEAR_CALL" in line]
        self.assertEqual(len(rows), 1)


class TestTradierErrorLoggingAndOrderPayload(unittest.TestCase):
    def test_post_logs_status_code_and_response_body_before_raising(self):
        client = bot.TradierClient()
        mock_resp = MagicMock()
        mock_resp.status_code = 400
        mock_resp.text = "Invalid parameter, tag: contains invalid characters."
        mock_resp.raise_for_status.side_effect = bot.requests.HTTPError("400 Client Error")

        with patch("bot.requests.post", return_value=mock_resp), self.assertLogs("BullPutBot", level="ERROR") as cm:
            with self.assertRaises(bot.requests.HTTPError):
                client._post("/accounts/VA123/orders", {"class": "multileg"})

        self.assertTrue(
            any("HTTP 400" in line and "Invalid parameter, tag: contains invalid characters." in line for line in cm.output)
        )

    def test_place_multileg_order_default_and_sanitized_tags(self):
        client = bot.TradierClient()
        client.account_id = "VA123"
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"order": {"id": 99999, "status": "ok"}}

        with patch("bot.requests.post", return_value=mock_resp) as mock_post:
            oid = client.place_multileg_order(
                underlying="XLP",
                order_type="credit",
                duration="day",
                limit_price=0.60,
                leg0_symbol="XLP270129P00086000",
                leg0_side="sell_to_open",
                leg1_symbol="XLP270129P00082000",
                leg1_side="buy_to_open",
                quantity=1,
            )
            self.assertEqual(oid, "99999")
            payload = mock_post.call_args[1]["data"]
            self.assertEqual(payload["tag"], "bullputbot")
            self.assertNotIn("_", payload["tag"])

            # Underscores passed explicitly are sanitized cleanly
            client.place_multileg_order(
                underlying="XLP",
                order_type="debit",
                duration="gtc",
                limit_price=0.30,
                leg0_symbol="XLP270129P00086000",
                leg0_side="buy_to_close",
                leg1_symbol="XLP270129P00082000",
                leg1_side="sell_to_close",
                quantity=1,
                tag="legacy_bad_tag",
            )
            payload2 = mock_post.call_args[1]["data"]
            self.assertEqual(payload2["tag"], "legacy-bad-tag")
            self.assertNotIn("_", payload2["tag"])

    def test_take_profit_and_risk_exit_use_valid_tradier_tags(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        b = bot.BullPutBot.__new__(bot.BullPutBot)
        b.db = bot.StateDB(db_path=os.path.join(tmpdir.name, "tags.db"))
        b.tradier = MagicMock()
        b.tradier.place_multileg_order.return_value = "ORD1"
        b._walk_limit_order = MagicMock(return_value=1.20)

        b.place_take_profit("XLP", "XLP270129P00086000", "XLP270129P00082000", 0.60, 1)
        tp_tag = b.tradier.place_multileg_order.call_args[1]["tag"]
        self.assertRegex(tp_tag, r"^[A-Za-z0-9-]+$")
        self.assertNotIn("_", tp_tag)

        pos = {
            "symbol": "XLP",
            "short_symbol": "XLP270129P00086000",
            "long_symbol": "XLP270129P00082000",
            "spread_width": 4.0,
            "quantity": 1,
        }
        b.walk_and_close_spread(pos, close_mid=1.20, close_ask=1.30)
        exit_tag = b.tradier.place_multileg_order.call_args[1]["tag"]
        self.assertRegex(exit_tag, r"^[A-Za-z0-9-]+$")
        self.assertNotIn("_", exit_tag)


class TestPhase4MacroTuningAndBugFixes(unittest.TestCase):
    def _make_history_df(self, closes, atr_range=1.0):
        return pd.DataFrame({
            "open": closes,
            "high": [c + atr_range / 2.0 for c in closes],
            "low": [c - atr_range / 2.0 for c in closes],
            "close": closes,
            "volume": [1_000_000] * len(closes),
        })

    def _make_bot(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        db_path = os.path.join(tmpdir.name, "p4.db")
        journal_path = os.path.join(tmpdir.name, "journal.csv")

        p_journal = patch.object(bot, "JOURNAL_FILE", journal_path)
        p_journal.start()
        self.addCleanup(p_journal.stop)

        b = bot.BullPutBot.__new__(bot.BullPutBot)
        b.db = bot.StateDB(db_path=db_path)
        b.tradier = MagicMock()
        b.ai = MagicMock()
        b.scan_count = 0
        b.history_cache = {}
        b.stop_breach_counts = {}
        b.shadow_logged_today = set()
        b.veto_logged_keys = set()
        b.market_circuit_breaker_tripped = MagicMock(return_value=False)
        return b, journal_path

    def test_macro_and_news_schemas_and_prompts_exclude_scheduled_releases(self):
        # Verify Pydantic field descriptions (sent to Gemini JSON schema) forbid scheduled-release halts
        sys_desc = bot.MacroRiskDigest.model_fields["systemic_halt"].description
        self.assertIn("NEVER", sys_desc)
        self.assertIn("PCE", sys_desc)
        self.assertNotIn("within 24 hours", sys_desc)

        veto_desc = bot.NewsVetoDecision.model_fields["veto"].description
        self.assertIn("regulatory shutdown", veto_desc)
        self.assertNotIn("Tier-1 macro", veto_desc)

        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        db = bot.StateDB(db_path=os.path.join(tmpdir.name, "p4_prompts.db"))
        analyst = bot.GeminiRiskAnalyst.__new__(bot.GeminiRiskAnalyst)
        analyst.db = db
        analyst.news_key = "k"
        analyst.model = "gemini-test"
        analyst.gemini = MagicMock()

        macro_resp = MagicMock()
        macro_resp.text = '{"systemic_halt": false, "stressed_sectors": [], "summary": "calm"}'
        veto_resp = MagicMock()
        veto_resp.text = '{"veto": false, "reason": "no shock"}'
        analyst.gemini.models.generate_content.side_effect = [macro_resp, veto_resp]

        with patch.object(analyst, "_query_freenews", return_value=(True, [("PCE ahead", "- [2026-12-22] PCE ahead")], "OK")):
            with patch("bot.time.sleep"):
                veto, _ = analyst.should_veto_news("XLP", "Defensive_Equities")
        self.assertFalse(veto)
        calls = analyst.gemini.models.generate_content.call_args_list
        macro_prompt = calls[0][1]["contents"]
        veto_prompt = calls[1][1]["contents"]
        self.assertIn("NEVER set systemic_halt=true for routine scheduled economic releases", macro_prompt)
        self.assertNotIn("within 24 hours", macro_prompt)
        self.assertIn("regulatory shutdown", veto_prompt)
        self.assertNotIn("within 24 hours", veto_prompt)

    def test_macro_gemini_error_sets_cooldown_to_protect_freenews_quota(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        db = bot.StateDB(db_path=os.path.join(tmpdir.name, "gem_err.db"))
        analyst = bot.GeminiRiskAnalyst.__new__(bot.GeminiRiskAnalyst)
        analyst.db = db
        analyst.news_key = "k"
        analyst.model = "gemini-test"
        analyst.gemini = MagicMock()
        analyst.gemini.models.generate_content.side_effect = RuntimeError("503 unavailable")

        mock_query = MagicMock(return_value=(True, [("Headline", "- Headline")], "OK"))
        with patch.object(analyst, "_query_freenews", mock_query), patch("bot.time.sleep"):
            d1 = analyst.get_macro_risk_digest()
            self.assertTrue(d1.systemic_halt)
            first_calls = mock_query.call_count
            self.assertEqual(first_calls, len(config.MACRO_NEWS_QUERIES))

            # Second call within cooldown must NOT re-query FreeNewsAPI
            d2 = analyst.get_macro_risk_digest()
            self.assertTrue(d2.systemic_halt)
            self.assertIn("cooldown", d2.summary)
            self.assertEqual(mock_query.call_count, first_calls)

    def test_walk_and_fill_spread_uses_sandbox_room_and_respects_max_risk_floor(self):
        b, _ = self._make_bot()
        b.tradier.place_multileg_order.return_value = "ORD50"
        b._walk_limit_order = MagicMock(return_value=0.60)

        # $3-wide Bull Put with mid=$0.65 -> mid - $0.25 = $0.40, 15% floor = $0.45,
        # but $250 max risk floor requires >= $3.00 - $2.50 = $0.50!
        cand_3w_bp = {
            "symbol": "XLP",
            "spread_width": 3.0,
            "mid_credit": 0.65,
            "short_put": {"symbol": "XLP270129P00085000", "strike": 85.0},
            "long_put": {"symbol": "XLP270129P00082000", "strike": 82.0},
        }
        with patch.object(config, "MAX_SLIPPAGE_FROM_MID", 0.25):
            b.walk_and_fill_spread(cand_3w_bp)
        bound_3w_bp = b._walk_limit_order.call_args[0][4]
        self.assertAlmostEqual(bound_3w_bp, 0.50, places=2)

        # $3-wide Bear Call with mid=$0.65 -> $250 max risk floor also enforces >= $0.50 and tag="bearcallbot"
        cand_3w_bc = {
            "strategy": "BEAR_CALL",
            "symbol": "IWM",
            "spread_width": 3.0,
            "mid_credit": 0.65,
            "short_call": {"symbol": "IWM270129C00205000", "strike": 205.0},
            "long_call": {"symbol": "IWM270129C00208000", "strike": 208.0},
        }
        with patch.object(config, "MAX_SLIPPAGE_FROM_MID", 0.25):
            b.walk_and_fill_spread(cand_3w_bc)
        bound_3w_bc = b._walk_limit_order.call_args[0][4]
        self.assertAlmostEqual(bound_3w_bc, 0.50, places=2)
        self.assertEqual(b.tradier.place_multileg_order.call_args[1]["tag"], "bearcallbot")

        # $2-wide spread with mid=$0.65 -> 15% floor = $0.30, $250 risk floor < 0, mid - $0.25 = $0.40 -> bound = $0.40
        cand_2w = {
            "symbol": "XLP",
            "spread_width": 2.0,
            "mid_credit": 0.65,
            "short_put": {"symbol": "XLP270129P00085000", "strike": 85.0},
            "long_put": {"symbol": "XLP270129P00083000", "strike": 83.0},
        }
        with patch.object(config, "MAX_SLIPPAGE_FROM_MID", 0.25):
            b.walk_and_fill_spread(cand_2w)
        bound_2w = b._walk_limit_order.call_args[0][4]
        self.assertAlmostEqual(bound_2w, 0.40, places=2)

    def test_veto_news_deduplicated_within_macro_bucket(self):
        b, journal_path = self._make_bot()
        closes = [100.0 + 0.2 * i for i in range(200)] + [142.0, 140.0, 138.0, 136.0, 135.0, 134.0, 133.0, 132.5, 132.0, 131.5]
        df = self._make_history_df(closes, atr_range=1.0)
        b.get_daily_history = MagicMock(return_value=df)
        b.tradier.get_quotes.return_value = {"XLP": {"last": 131.0}}
        fake_cand = {
            "symbol": "XLP",
            "expiration": "2027-01-29",
            "short_put": {"symbol": "XLP270129P00085000", "strike": 85.0, "greeks": {"delta": -0.25}},
            "long_put": {"symbol": "XLP270129P00082000", "strike": 82.0},
            "spread_width": 3.0,
            "mid_credit": 0.60,
            "ivr": 54.0,
        }
        b.select_bull_put_spread = MagicMock(return_value=fake_cand)
        b.ai.should_veto_news.return_value = (True, "Macro halt: bank contagion")

        with patch.object(config, "ALL_TICKERS", ["XLP"]):
            # Three consecutive 3-minute scans in the same 45-min bucket -> 1 journal row
            with patch.object(b.db, "current_macro_bucket", return_value="2026-12-22_14"):
                b.scan_for_entries()
                b.scan_for_entries()
                b.scan_for_entries()
            # Next 45-min bucket -> allowed to log once again
            with patch.object(b.db, "current_macro_bucket", return_value="2026-12-22_15"):
                b.scan_for_entries()

        with open(journal_path, "r") as f:
            rows = [line for line in f.read().splitlines() if "VETO_NEWS" in line]
        self.assertEqual(len(rows), 2)
        self.assertIn("XLP270129P00085000", rows[0])

    def test_select_spread_falls_back_across_strikes_and_expirations_and_rejects_zero_quotes(self):
        b, _ = self._make_bot()
        exp_weekly = (bot.today_et() + timedelta(days=37)).strftime("%Y-%m-%d")
        exp_monthly = (bot.today_et() + timedelta(days=42)).strftime("%Y-%m-%d")
        b.tradier.get_expirations.return_value = [exp_weekly, exp_monthly]

        closes = [100.0 + (0.5 if i % 2 == 0 else -0.5) for i in range(120)] + [
            100.0 + (2.5 if i % 2 == 0 else -2.5) for i in range(100)
        ]
        df = self._make_history_df(closes, atr_range=1.0)

        # Weekly (closer to 37 DTE) has a zero-quote protective leg (must be rejected!),
        # Monthly has two valid short puts: -0.25 fails credit_low, -0.29 passes cleanly ($3 width, max risk $195 <= $250).
        weekly_chain = [
            {"symbol": "W_S", "option_type": "put", "strike": 95.0, "bid": 1.00, "ask": 1.10, "greeks": {"delta": -0.25, "mid_iv": 0.90}},
            {"symbol": "W_L", "option_type": "put", "strike": 92.0, "bid": 0.00, "ask": 0.00, "greeks": {"delta": -0.14, "mid_iv": 0.90}},
        ]
        monthly_chain = [
            {"symbol": "M_S1", "option_type": "put", "strike": 95.0, "bid": 0.50, "ask": 0.60, "greeks": {"delta": -0.25, "mid_iv": 0.90}},
            {"symbol": "M_S2", "option_type": "put", "strike": 96.0, "bid": 1.30, "ask": 1.40, "greeks": {"delta": -0.29, "mid_iv": 0.90}},
            {"symbol": "M_L1", "option_type": "put", "strike": 93.0, "bid": 0.25, "ask": 0.35, "greeks": {"delta": -0.15, "mid_iv": 0.90}},
            {"symbol": "M_L2", "option_type": "put", "strike": 92.0, "bid": 0.15, "ask": 0.25, "greeks": {"delta": -0.12, "mid_iv": 0.90}},
        ]
        b.tradier.get_option_chain.side_effect = lambda sym, exp: weekly_chain if exp == exp_weekly else monthly_chain

        cand = b.select_bull_put_spread("XLF", 100.0, df, sma_200=95.0)
        self.assertIsNotNone(cand)
        self.assertEqual(cand["expiration"], exp_monthly)
        self.assertEqual(cand["short_put"]["symbol"], "M_S2")
        # M_L2 ($4 width, $285 max risk > $250) is dynamically filtered out; falls back to M_L1 ($3 width, $195 risk)
        self.assertEqual(cand["long_put"]["symbol"], "M_L1")
        self.assertEqual(cand["spread_width"], 3.0)

    def test_manage_exits_skips_stale_zero_long_quote(self):
        b, _ = self._make_bot()
        exp_str = (bot.today_et() + timedelta(days=35)).strftime("%Y-%m-%d")
        b.db.add_spread({
            "symbol": "XLP",
            "sector": "Defensive_Equities",
            "expiration": exp_str,
            "short_symbol": "XLP270129P00085000",
            "long_symbol": "XLP270129P00082000",
            "spread_width": 3.0,
            "quantity": 1,
            "entry_credit": 0.60,
            "tp_order_id": "TP1",
            "opened_at": "2026-12-22T10:15:00-05:00",
            "entry_rsi": 40.0,
            "entry_ivr": 54.0,
            "ai_notes": "ok",
        })
        b.tradier.get_order_status.return_value = {"status": "open", "avg_fill_price": 0.0}
        b.tradier.get_quotes.return_value = {
            "XLP270129P00085000": {"bid": 1.40, "ask": 1.60},
            "XLP270129P00082000": {"bid": 0.0, "ask": 0.0},
        }
        b.walk_and_close_spread = MagicMock()
        b.manage_exits()
        b.manage_exits()
        b.walk_and_close_spread.assert_not_called()
        self.assertEqual(b.stop_breach_counts, {})

    def test_compute_rsi_zero_loss_returns_100_not_nan(self):
        rising = pd.Series([100.0 + i for i in range(30)])
        rsi_up = bot.compute_rsi(rising, 14)
        self.assertEqual(rsi_up, 100.0)
        flat = pd.Series([100.0] * 30)
        rsi_flat = bot.compute_rsi(flat, 14)
        self.assertEqual(rsi_flat, 50.0)


class TestLiveBearCallsAndAsymmetricStopLoss(unittest.TestCase):
    def _make_history_df(self, closes, atr_range=1.5):
        return pd.DataFrame({
            "open": closes,
            "high": [c + atr_range / 2.0 for c in closes],
            "low": [c - atr_range / 2.0 for c in closes],
            "close": closes,
            "volume": [1_000_000] * len(closes),
        })

    def _make_downtrend_df(self):
        # Confirmed downtrend below falling SMA200 (~110) with an overbought bounce (RSI >= 54)
        closes = [130.0 - 0.2 * i + (0.6 if i % 2 == 0 else -0.6) for i in range(195)] + [
            86.0, 87.5, 89.0, 90.5, 92.0, 93.5, 95.0, 96.5, 98.0, 99.0
        ]
        return self._make_history_df(closes, atr_range=1.5)

    def _make_bot(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        db_path = os.path.join(tmpdir.name, "live_bc.db")
        journal_path = os.path.join(tmpdir.name, "journal.csv")

        p_journal = patch.object(bot, "JOURNAL_FILE", journal_path)
        p_journal.start()
        self.addCleanup(p_journal.stop)

        b = bot.BullPutBot.__new__(bot.BullPutBot)
        b.db = bot.StateDB(db_path=db_path)
        b.tradier = MagicMock()
        b.ai = MagicMock()
        b.scan_count = 0
        b.history_cache = {}
        b.stop_breach_counts = {}
        b.shadow_logged_today = set()
        b.veto_logged_keys = set()
        b.market_circuit_breaker_tripped = MagicMock(return_value=False)
        return b, journal_path

    def test_live_bear_call_executes_when_enabled_and_whitelisted(self):
        b, journal_path = self._make_bot()
        df_bear = self._make_downtrend_df()
        exp_str = (bot.today_et() + timedelta(days=37)).strftime("%Y-%m-%d")

        b.get_daily_history = MagicMock(return_value=df_bear)
        b.tradier.get_quotes.return_value = {
            "FXI": {"last": 100.0, "prevclose": 99.0},
            "SPY": {"last": 700.0, "prevclose": 700.0},
            "QQQ": {"last": 600.0, "prevclose": 600.0},
        }
        b.tradier.get_expirations.return_value = [exp_str]
        b.tradier.get_option_chain.return_value = [
            {"symbol": "FXI270127C00105000", "option_type": "call", "strike": 105.0, "bid": 1.25, "ask": 1.35, "greeks": {"delta": 0.25, "mid_iv": 0.45}},
            {"symbol": "FXI270127C00108000", "option_type": "call", "strike": 108.0, "bid": 0.45, "ask": 0.55, "greeks": {"delta": 0.14, "mid_iv": 0.45}},
        ]
        b.ai.should_veto_news.return_value = (False, "No shock")
        b.ai.review_trade_setup.return_value = (True, "Bear Call structure sound")
        b.walk_and_fill_spread = MagicMock(return_value=0.80)
        b.place_take_profit = MagicMock(return_value="TP_BC_1")

        with (
            patch.object(config, "ALL_TICKERS", ["FXI"]),
            patch.object(config, "ENABLE_LIVE_BEAR_CALLS", True),
            patch.object(config, "BEAR_CALL_ALLOWED_SYMBOLS", ("FXI",)),
        ):
            b.scan_for_entries()

        b.ai.should_veto_news.assert_called_once_with("FXI", "International", strategy="BEAR_CALL")
        b.ai.review_trade_setup.assert_called_once()
        b.walk_and_fill_spread.assert_called_once()
        b.place_take_profit.assert_called_once_with("FXI", "FXI270127C00105000", "FXI270127C00108000", 0.80, 1)

        spreads = b.db.get_active_spreads()
        self.assertEqual(len(spreads), 1)
        self.assertEqual(spreads[0]["symbol"], "FXI")
        self.assertEqual(spreads[0]["spread_type"], "BEAR_CALL")
        self.assertEqual(spreads[0]["tp_order_id"], "TP_BC_1")
        self.assertEqual(b.db.count_entries_today(), 1)

        with open(journal_path, "r") as f:
            open_rows = [line for line in f.read().splitlines() if ",OPEN," in line]
        self.assertEqual(len(open_rows), 1)
        self.assertIn("[BEAR_CALL]", open_rows[0])

    def test_bear_call_falls_back_to_shadow_for_non_whitelisted_or_post_daily_cap(self):
        b, journal_path = self._make_bot()
        df_bear = self._make_downtrend_df()
        exp_str = (bot.today_et() + timedelta(days=37)).strftime("%Y-%m-%d")

        b.get_daily_history = MagicMock(return_value=df_bear)
        b.tradier.get_quotes.return_value = {
            "XLK": {"last": 100.0, "prevclose": 99.0},
            "IWM": {"last": 100.0, "prevclose": 99.0},
            "SPY": {"last": 700.0, "prevclose": 700.0},
            "QQQ": {"last": 600.0, "prevclose": 600.0},
        }
        b.tradier.get_expirations.return_value = [exp_str]

        def _chain(sym, _exp):
            return [
                {"symbol": f"{sym}270127C00105000", "option_type": "call", "strike": 105.0, "bid": 1.25, "ask": 1.35, "greeks": {"delta": 0.25, "mid_iv": 0.45}},
                {"symbol": f"{sym}270127C00108000", "option_type": "call", "strike": 108.0, "bid": 0.45, "ask": 0.55, "greeks": {"delta": 0.14, "mid_iv": 0.45}},
            ]

        b.tradier.get_option_chain.side_effect = _chain

        # 1. XLK is excluded from BEAR_CALL_ALLOWED_SYMBOLS -> must log SHADOW_NOT_WHITELISTED without orders/AI
        with (
            patch.object(config, "ALL_TICKERS", ["XLK"]),
            patch.object(config, "ENABLE_LIVE_BEAR_CALLS", True),
            patch.object(config, "BEAR_CALL_SHADOW_ENABLED", True),
        ):
            b.scan_for_entries()

        b.ai.should_veto_news.assert_not_called()
        b.tradier.place_multileg_order.assert_not_called()
        self.assertEqual(b.db.get_active_spreads(), [])

        # 2. Simulate MAX_NEW_ENTRIES_PER_DAY already hit today -> whitelisted IWM falls back to SHADOW_CAP_FALLBACK
        b.db.log_journal("OPEN", "GLD", "Commodities_Energy", exp_str, "GLD_S", "GLD_L", 40.0, 50.0, 0.75)
        self.assertEqual(b.db.count_entries_today(), 1)

        with (
            patch.object(config, "ALL_TICKERS", ["IWM"]),
            patch.object(config, "ENABLE_LIVE_BEAR_CALLS", True),
            patch.object(config, "BEAR_CALL_SHADOW_ENABLED", True),
        ):
            b.scan_for_entries()

        b.ai.should_veto_news.assert_not_called()
        b.tradier.place_multileg_order.assert_not_called()

        with open(journal_path, "r") as f:
            contents = f.read()
        self.assertIn("SHADOW_NOT_WHITELISTED", contents)
        self.assertIn("SHADOW_CAP_FALLBACK", contents)

    def test_asymmetric_stop_loss_confirmation_bull_put_2_scans_vs_bear_call_1_scan(self):
        b, _ = self._make_bot()
        exp_str = (bot.today_et() + timedelta(days=35)).strftime("%Y-%m-%d")

        # Add 1 Bull Put (XLV, P) and 1 Bear Call (IWM, C), each with entry_credit=0.60 -> stop_trigger=1.20
        b.db.add_spread({
            "symbol": "XLV",
            "sector": "Rates_Defensive",
            "expiration": exp_str,
            "short_symbol": "XLV270122P00140000",
            "long_symbol": "XLV270122P00137000",
            "spread_width": 3.0,
            "quantity": 1,
            "entry_credit": 0.60,
            "tp_order_id": "TP_BP",
            "opened_at": "2026-12-20T10:05:00-05:00",
            "entry_rsi": 42.0,
            "entry_ivr": 45.0,
            "ai_notes": "bp",
        })
        b.db.add_spread({
            "symbol": "IWM",
            "sector": "Broad_Index",
            "expiration": exp_str,
            "short_symbol": "IWM270122C00215000",
            "long_symbol": "IWM270122C00218000",
            "spread_width": 3.0,
            "quantity": 1,
            "entry_credit": 0.60,
            "tp_order_id": "TP_BC",
            "opened_at": "2026-12-20T10:10:00-05:00",
            "entry_rsi": 58.0,
            "entry_ivr": 48.0,
            "ai_notes": "[BEAR_CALL] bc",
        })

        b.tradier.get_order_status.return_value = {"status": "open", "avg_fill_price": 0.0}
        # Both positions breach 2.0x stop ($1.30 mid >= $1.20 stop)
        quote_map = {
            "XLV270122P00140000": {"bid": 2.10, "ask": 2.30},
            "XLV270122P00137000": {"bid": 0.80, "ask": 1.00},
            "IWM270122C00215000": {"bid": 2.10, "ask": 2.30},
            "IWM270122C00218000": {"bid": 0.80, "ask": 1.00},
        }
        b.tradier.get_quotes.side_effect = lambda syms: {s: quote_map[s] for s in syms}
        b._cancel_and_verify = MagicMock(return_value=("canceled", 0.0))
        b.walk_and_close_spread = MagicMock(return_value=1.32)

        # Scan 1: Bear Call (1-scan confirm) MUST close immediately; Bull Put (2-scan confirm) stays open at breach 1/2
        b.manage_exits()
        self.assertEqual(b.walk_and_close_spread.call_count, 1)
        closed_pos_scan1 = b.walk_and_close_spread.call_args[0][0]
        self.assertEqual(closed_pos_scan1["symbol"], "IWM")
        remaining = b.db.get_active_spreads()
        self.assertEqual([p["symbol"] for p in remaining], ["XLV"])
        self.assertEqual(b.stop_breach_counts.get("XLV"), 1)

        # Scan 2: Bull Put hits 2/2 confirmation and closes
        b.manage_exits()
        self.assertEqual(b.walk_and_close_spread.call_count, 2)
        closed_pos_scan2 = b.walk_and_close_spread.call_args[0][0]
        self.assertEqual(closed_pos_scan2["symbol"], "XLV")
        self.assertEqual(b.db.get_active_spreads(), [])


if __name__ == "__main__":
    unittest.main()
