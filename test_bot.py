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
            self.assertEqual(config.MAX_SPREAD_BID_ASK, 0.25)
            self.assertEqual(config.TRADIER_BASE_URL, "https://api.tradier.com/v1")

        with patch.dict(os.environ, {"TRADIER_ENV": "sandbox"}):
            importlib.reload(config)
            self.assertTrue(config.IS_SANDBOX)
            self.assertEqual(config.MAX_SPREAD_BID_ASK, 1.25)
            self.assertEqual(config.TRADIER_BASE_URL, "https://sandbox.tradier.com/v1")

    def test_startup_guardrail_fails_fast_in_prod_with_sandbox_threshold(self):
        with patch.dict(os.environ, {"TRADIER_ENV": "prod"}):
            with patch.object(config, "MAX_SPREAD_BID_ASK", 1.25):
                with self.assertRaises(RuntimeError):
                    bot.validate_environment_guardrails()

    def test_startup_guardrail_passes_in_prod_with_prod_threshold(self):
        with patch.dict(os.environ, {"TRADIER_ENV": "prod"}):
            with patch.object(config, "MAX_SPREAD_BID_ASK", 0.25):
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


if __name__ == "__main__":
    unittest.main()
