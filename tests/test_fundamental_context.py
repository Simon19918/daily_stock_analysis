# -*- coding: utf-8 -*-
"""
Tests for structured fundamental context (P0).
"""

import os
import sys
import time
import unittest
from threading import BoundedSemaphore, Event
from types import SimpleNamespace
from unittest.mock import patch

from datetime import date, datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data_provider.base import DataFetcherManager
from src.analyzer import AnalysisResult, stabilize_decision_with_structure


class _DummyFetcher:
    def __init__(self, name: str, priority: int, rankings=None):
        self.name = name
        self.priority = priority
        self._rankings = rankings

    def get_sector_rankings(self, _n: int = 5):
        return self._rankings


class _DummyBoardFetcher:
    def __init__(self, name: str, priority: int, boards=None):
        self.name = name
        self.priority = priority
        self._boards = boards or []

    def get_belong_board(self, _stock_code: str):
        return self._boards


class TestFundamentalContext(unittest.TestCase):
    def test_strict_local_industry_failure_does_not_activate_another_vendor(self):
        from unittest.mock import Mock

        vendor = Mock(name="external")
        vendor.name = "external"
        cfg = SimpleNamespace(market_review_cn_tushare_only=True, qt_sector_env_file="unused")
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(DataFetcherManager, "_init_default_fetchers", lambda m: m._fetchers.append(vendor)):
            manager = DataFetcherManager()
        with patch.object(manager._qt_sectors, "_read", side_effect=OSError("private_detail")):
            self.assertEqual(manager.get_sector_rankings(), ([], []))
            self.assertEqual(manager.get_belong_boards("600001"), [])
            self.assertEqual(manager.get_concept_rankings(), ([], []))
            self.assertEqual(manager.get_board_movers_sample_rankings(), ([], []))
        vendor.get_sector_rankings.assert_not_called()
        vendor.get_belong_board.assert_not_called()
        vendor.get_concept_rankings.assert_not_called()
        vendor.get_board_movers_sample_rankings.assert_not_called()

    def test_qt_stock_and_sector_moneyflow_share_dates_units_and_avoid_external_fallback(self):
        from data_provider.qt_sector import QtSectorReader
        from data_provider.tushare_fetcher import TushareFetcher

        fetcher = TushareFetcher.__new__(TushareFetcher)
        fetcher._api = object()
        manager = DataFetcherManager(fetchers=[fetcher])
        reader = manager._qt_sectors = QtSectorReader("unused", fetcher)
        cfg = SimpleNamespace(tushare_token="configured", market_review_cn_tushare_only=True)
        symbols = ["000541.SZ", "600001.SH", "000002.SZ", "920111.BJ"]
        rows = pd.DataFrame([
            dict(ts_code=s, trade_date="20260605", buy_lg_amount=x, sell_lg_amount=2,
                 buy_elg_amount=1.25, sell_elg_amount=0.25, net_mf_amount=9999)
            for s, x in zip(symbols, [4, 0.5, 0, 3])
        ])
        members = [(symbols[0], "A", "照明"), (symbols[1], "A", "照明"), (symbols[2], "B", "电池")]
        calls = []

        def api(method, **kwargs):
            self.assertEqual(method, "moneyflow")
            if "ts_code" in kwargs:
                return rows.iloc[:1]
            calls.append(kwargs["trade_date"])
            return rows

        with patch("src.config.get_config", return_value=cfg), \
                patch.object(fetcher, "_get_china_now", return_value=datetime(2026, 6, 6, 10)), \
                patch.object(fetcher, "_get_trade_dates", return_value=["20260605"]), \
                patch.object(fetcher, "_invoke_pro_api", side_effect=api) as pro, \
                patch.object(fetcher, "get_traded_symbols", return_value=set(symbols)), \
                patch.object(reader, "_read", return_value=members), \
                patch.object(manager._fundamental_adapter, "get_sector_capital_flow") as sectors, \
                patch.object(manager._fundamental_adapter, "get_capital_flow") as backup:
            ctx = manager.get_capital_flow_context("000541", budget_seconds=3)
            self.assertEqual(ctx["data"]["stock_flow"]["main_net_inflow"], 30000)
            result = ctx["data"]["sector_rankings"]
            self.assertEqual(result["trade_date"], "2026-06-05")
            self.assertEqual(result["top"], [{"name": "照明", "net_inflow": 25000}])
            self.assertEqual(result["bottom"], [{"name": "电池", "net_inflow": -10000}])
            self.assertEqual((result["stock_count"], result["traded_count"]), (3, 4))
            self.assertEqual((result["unclassified_count"], result["unclassified_net_inflow"]), (1, 20000))
            self.assertEqual(calls, ["20260605"])
            with patch.object(reader, "get_sector_capital_flow", side_effect=TimeoutError("private_detail")):
                partial = manager.get_capital_flow_context("000541", budget_seconds=3)
                self.assertEqual(partial["data"]["stock_flow"], ctx["data"]["stock_flow"])
                self.assertEqual(partial["data"]["sector_rankings"], {"top": [], "bottom": []})
                self.assertNotIn("private_detail", str(partial))
            pro.side_effect = TimeoutError("private_detail")
            failed = manager.get_capital_flow_context("000541", budget_seconds=3)
            self.assertEqual(failed["status"], "failed")
            self.assertNotIn("private_detail", str(failed))
            sectors.assert_not_called()
            backup.assert_not_called()

    def test_sector_flow_rejects_partial_or_ambiguous_inputs_and_recovers(self):
        from data_provider.qt_sector import QtSectorReader
        from unittest.mock import Mock

        fetcher = Mock()
        fetcher._token_scope = ("test", "test")
        self.enterContext(patch.object(QtSectorReader, "_flow_cache", None))
        fetcher.get_traded_symbols.return_value = {"600001.SH", "000001.SZ"}
        reader = QtSectorReader("unused", fetcher)
        rows = pd.DataFrame([dict(ts_code=code, trade_date="20260605", buy_lg_amount=2,
                                  sell_lg_amount=1, buy_elg_amount=3, sell_elg_amount=2)
                             for code in sorted(fetcher.get_traded_symbols.return_value)])
        members = [("600001.SH", "1", "A"), ("000001.SZ", "2", "B")]
        with patch.object(reader, "_read", return_value=members) as read:
            for invalid in (rows.iloc[:1], rows.assign(trade_date="20260604"),
                            pd.concat([rows, rows.iloc[:1]]), rows.assign(buy_lg_amount=-1),
                            rows.assign(buy_lg_amount=np.nan)):
                fetcher._invoke_pro_api.return_value = invalid
                with self.assertRaises(ValueError):
                    reader.get_sector_capital_flow("2026-06-05")
            fetcher._invoke_pro_api.return_value = rows
            read.return_value = members + [("600001.SH", "2", "B")]
            with self.assertRaises(ValueError):
                reader.get_sector_capital_flow("2026-06-05")
            read.return_value = members
            result = reader.get_sector_capital_flow("2026-06-05")
            self.assertEqual([x["name"] for x in result["top"]], ["A", "B"])
            self.assertFalse(result["bottom"])
            result["top"].clear()
            fetcher._invoke_pro_api.reset_mock()
            self.assertTrue(reader.get_sector_capital_flow("2026-06-05")["top"])
            fetcher._invoke_pro_api.assert_not_called()
            with self.assertRaises(ValueError):
                reader.get_sector_capital_flow("2026-06-08")
            fetcher._invoke_pro_api.assert_called_once()

    def test_local_industry_keeps_concepts_and_survives_external_failure(self):
        from data_provider.qt_sector import QtSectorReader

        network = _DummyBoardFetcher("network", 1, [{"name": "LED", "code": "BK1"}])
        manager = DataFetcherManager(fetchers=[network])
        manager._qt_sectors = QtSectorReader("unused")
        with patch.object(manager._qt_sectors, "_read", return_value=[("801115.SI", "照明设备Ⅱ")]) as read:
            rows = manager.get_belong_boards("000541.SZ")
            self.assertEqual([r["name"] for r in rows], ["LED", "照明设备Ⅱ"])
            self.assertIn("000541.SZ", read.call_args.args[1])
            network._boards = []
            self.assertEqual(manager.get_belong_boards("000541")[0]["code"], "801115.SI")
            read.return_value = []
            self.assertEqual(manager.get_belong_boards("000541"), [])

    def test_local_sector_priority_and_unconfirmed_fallback(self):
        from data_provider.qt_sector import QtSectorReader

        fallback = _DummyFetcher("network", 1, ([{"name": "external"}], [{"name": "other"}]))
        manager = DataFetcherManager(fetchers=[fallback])
        manager._qt_sectors = QtSectorReader("unused")
        rows = [("照明设备Ⅱ", 1.7399, 12, 12, 12, None), ("银行", -1, 42, 42, 42, None)]
        with patch.object(manager._qt_sectors, "_read", return_value=rows) as query:
            ctx = manager.get_board_context("000541.SZ", budget_seconds=2)
            self.assertEqual(ctx["source_chain"][0]["provider"], "qt.trade_sector_daily")
            self.assertEqual(ctx["data"]["top"][0]["change_pct"], 1.7399)
            self.assertEqual(ctx["data"]["bottom"][0]["name"], "银行")
            self.assertEqual(len(query.call_args.args[1]), 2)
            for invalid in ([], [("照明设备Ⅱ", 1.7399, 12, 3, 3, None)], [("银行", None, 42, 42, 42, None)]):
                query.return_value = invalid
                self.assertEqual(manager.get_sector_rankings(1)[0][0]["name"], "external")
            query.side_effect = OSError("private_detail")
            ctx = manager.get_board_context("000541", budget_seconds=2)
            self.assertEqual(ctx["data"]["top"][0]["name"], "external")
            self.assertNotIn("private_detail", str(ctx))

    def test_local_sector_requires_verified_full_day_suspensions(self):
        from data_provider.qt_sector import QtSectorReader
        from data_provider.tushare_fetcher import TushareFetcher

        fallback = _DummyFetcher("network", 1, ([{"name": "external"}], [{"name": "other"}]))
        manager = DataFetcherManager(fetchers=[fallback])
        provider = TushareFetcher.__new__(TushareFetcher)
        manager._qt_sectors = QtSectorReader("unused", provider)
        rows = [("A", 1, 12, 12, 11, "600001.SH"), ("B", -1, 8, 8, 7, "000002.SZ")]
        events = pd.DataFrame({
            "ts_code": ["600001.SH", "000002.SZ"], "trade_date": ["20260601"] * 2,
            "suspend_type": ["S", "S"], "suspend_timing": [None, None],
        })
        with patch("data_provider.qt_sector.get_effective_trading_date", return_value=date(2026, 6, 1)), \
                patch.object(manager._qt_sectors, "_read", return_value=rows) as query, \
                patch.object(provider, "_invoke_pro_api", return_value=events) as api:
            self.assertEqual(manager.get_sector_rankings(1)[0][0]["name"], "A")
            self.assertEqual(api.call_count, 1)
            self.assertEqual(api.call_args.args[0], "suspend_d")
            self.assertEqual(api.call_args.kwargs["trade_date"], "20260601")
            for invalid in (events.iloc[:1], events.assign(trade_date="20260529"),
                            events.assign(suspend_type="R"), events.assign(suspend_timing="09:30-10:00")):
                api.return_value = invalid
                self.assertEqual(manager.get_sector_rankings(1)[0][0]["name"], "external")
            api.return_value = events
            for bad in [(12, 11, 10, "600001.SH"), (12, 12, 10, "600001.SH"), (12, 12, 11, None)]:
                query.return_value = [("A", 1, *bad)]
                self.assertEqual(manager.get_sector_rankings(1)[0][0]["name"], "external")
            query.return_value = rows
            api.side_effect = TimeoutError()
            self.assertEqual(manager.get_sector_rankings(1)[0][0]["name"], "external")

    def test_local_sector_sql_requires_a_unique_flat_zero_turnover_bar(self):
        import sqlite3
        from contextlib import closing
        from data_provider.qt_sector import QtSectorReader

        reader = QtSectorReader("unused", SimpleNamespace(get_full_day_suspensions=lambda day: {"A"}))
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE trade_sw_index_member AS
                    SELECT 'A' ts_code, 'L' l2_code, 'SW2021' src, 1 is_active;
                CREATE TABLE trade_sw_index_classify AS
                    SELECT 'L' index_code, 'X' industry_name, 'L2' level, 'SW2021' src, 1 is_active;
                CREATE TABLE trade_sector_daily AS
                    SELECT 'X' sector_name, 2 sector_level, '2026-06-01' trade_date, 1 kline_stock_count, 0 change_pct;
                CREATE TABLE trade_stock_daily AS
                    SELECT 'A' stock_code, '2026-06-01' trade_date, 0 is_final, 0 volume, 0 amount,
                           5 open_price, 5 high_price, 5 low_price, 5 close_price;
            """)

            def read(sql, params):
                return db.execute(sql.replace("%s", "?"), tuple(day.isoformat() for day in params)).fetchall()

            with patch.object(reader, "_read", side_effect=read), \
                    patch("data_provider.qt_sector.get_effective_trading_date", return_value=date(2026, 6, 1)):
                self.assertEqual(reader.get_sector_rankings()[0][0]["name"], "X")
                for sql in ("UPDATE trade_stock_daily SET volume=1", "UPDATE trade_stock_daily SET amount=1",
                            "UPDATE trade_stock_daily SET high_price=6", "DELETE FROM trade_stock_daily",
                            "INSERT INTO trade_stock_daily SELECT * FROM trade_stock_daily"):
                    with self.subTest(sql=sql):
                        db.execute(sql)
                        with self.assertRaises(ValueError):
                            reader.get_sector_rankings()
                        db.rollback()

    def test_local_sector_read_only_and_cleanup(self):
        from data_provider.qt_sector import QtSectorReader

        with patch("data_provider.qt_sector.dotenv_values", return_value={
            "WUCAI_SQL_HOST": "localhost", "WUCAI_SQL_PORT": "3306", "WUCAI_SQL_DB": "fixture",
            "WUCAI_SQL_USERNAME": "reader", "WUCAI_SQL_PASSWORD": "fixture",
        }), patch("pymysql.connect") as connect:
            conn = connect.return_value
            cursor = conn.cursor.return_value.__enter__.return_value
            cursor.fetchall.side_effect = OSError("failure")
            with self.assertRaises(OSError):
                QtSectorReader("unused")._read("SELECT 1", ())
            self.assertEqual(cursor.execute.call_args_list[0].args[0], "START TRANSACTION READ ONLY")
            conn.rollback.assert_called_once()
            conn.close.assert_called_once()

    def test_dragon_tiger_daily_priority_cache_and_fallback(self):
        from data_provider.tushare_fetcher import TushareFetcher

        cfg = SimpleNamespace(tushare_token="test", fundamental_retry_max=1)
        with patch.object(TushareFetcher, "_init_api"), patch.object(TushareFetcher, "_determine_priority", return_value=1):
            fetcher = TushareFetcher()
        fetcher._api = object()
        manager = DataFetcherManager(fetchers=[fetcher])
        days = ["20261221", "20261218", "20261217", "20261201"]
        def daily(api, trade_date, fields):
            self.assertEqual(api, "top_list")
            codes = ["000541.SZ", "000541.SZ"] if trade_date != "20261218" else ["600519.SH"]
            return pd.DataFrame({"trade_date": trade_date, "ts_code": codes})

        with patch("src.config.get_config", return_value=cfg), \
                patch.object(fetcher, "_get_china_now", return_value=datetime(2026, 12, 21, 20)), \
                patch.object(fetcher, "_get_trade_dates", return_value=days), \
                patch.object(fetcher, "_invoke_pro_api", side_effect=daily) as pro, \
                patch.object(manager._fundamental_adapter, "get_dragon_tiger_flag") as backup:
            def read(code="000541.SZ"):
                return manager.get_dragon_tiger_context(code, budget_seconds=3)
            first = read()
            self.assertEqual(first["source_chain"][0]["provider"], "tushare.top_list")
            self.assertEqual(first["data"], {"is_on_list": True, "recent_count": 2, "latest_date": "2026-12-21"})
            self.assertEqual(read("600519")["data"]["recent_count"], 1)
            self.assertFalse(read("300750")["data"]["is_on_list"])
            self.assertEqual(pro.call_count, 3)
            backup.assert_not_called()

            days.append("20261216")
            pro.side_effect = None
            pro.return_value = pd.DataFrame()
            backup.return_value = {"status": "ok", "is_on_list": True, "recent_count": 1,
                                   "latest_date": "2026-12-18", "source_chain": ["dragon_tiger:stock_lhb_detail_em"]}
            recovered = read()
            self.assertEqual(recovered["data"]["recent_count"], 1)
            self.assertEqual(recovered["source_chain"][0]["provider"], "dragon_tiger:stock_lhb_detail_em")
            self.assertTrue(recovered["errors"])
            pro.side_effect = RuntimeError("积分不足 private_detail")
            backup.return_value = {"status": "failed", "errors": ["unavailable"]}
            failed = read()
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(failed["data"], {})
            self.assertNotIn("private_detail", str(failed))

    def test_tushare_stock_flow_preserves_windows_and_falls_back_on_invalid_latest(self):
        from data_provider.tushare_fetcher import TushareFetcher

        fetcher = TushareFetcher.__new__(TushareFetcher)
        fetcher._api = object()
        manager = DataFetcherManager(fetchers=[fetcher])
        dates = pd.bdate_range(end="2026-12-21", periods=11).strftime("%Y%m%d").tolist()[::-1]
        rows = [dict(ts_code="000541.SZ", trade_date=day, buy_lg_amount=i,
                     sell_lg_amount=2, buy_elg_amount=1.25, sell_elg_amount=0.25,
                     net_mf_amount=9999) for i, day in enumerate(dates)]
        cfg = SimpleNamespace(tushare_token="test", fundamental_retry_max=1)
        backup = {"stock_flow": {"main_net_inflow": 7}, "source_chain": ["backup"]}
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(fetcher, "_get_china_now", return_value=datetime(2026, 12, 21, 19)) as clock, \
                patch.object(fetcher, "_get_trade_dates", return_value=dates), \
                patch.object(fetcher, "_invoke_pro_api", side_effect=lambda *a, **kw: pd.DataFrame(rows[::-1])) as pro, \
                patch.object(manager._fundamental_adapter, "get_capital_flow", return_value=backup) as fallback, \
                patch.object(manager._fundamental_adapter, "get_sector_capital_flow", create=True,
                             side_effect=TimeoutError("sector timeout")):
            def read():
                return manager.get_capital_flow_context("000541.SZ", budget_seconds=2)

            ctx = read()
            self.assertEqual(ctx["source_chain"][0]["provider"], "tushare.moneyflow")
            self.assertEqual(ctx["data"]["stock_flow"], {
                "trade_date": "2026-12-21", "main_net_inflow": -10000,
                "inflow_5d": 50000, "inflow_10d": 350000,
            })
            self.assertEqual(pro.call_args.args[0], "moneyflow")
            self.assertEqual(pro.call_args.kwargs["ts_code"], "000541.SZ")
            clock.return_value = datetime(2026, 12, 21, 10)
            flow = read()["data"]["stock_flow"]
            self.assertEqual(flow["trade_date"], "2026-12-18")
            self.assertEqual(flow["main_net_inflow"], 0)
            rows[7]["sell_elg_amount"] = np.nan
            flow = read()["data"]["stock_flow"]
            self.assertIsNone(flow["inflow_10d"])
            self.assertEqual(flow["inflow_5d"], 100000)
            rows.pop(3)
            self.assertIsNone(read()["data"]["stock_flow"]["inflow_5d"])
            fallback.assert_not_called()
            rows.append(rows[1])
            self.assertEqual(read()["data"]["stock_flow"]["main_net_inflow"], 7)
            fallback.assert_called_once()
            pro.side_effect = RuntimeError("积分不足 private_detail")
            denied = read()
            self.assertEqual(denied["data"]["stock_flow"]["main_net_inflow"], 7)
            self.assertIn("tushare.moneyflow: permission denied", denied["errors"])
            self.assertNotIn("private_detail", str(denied))

    def test_holder_changes_match_names_and_separate_new_entrants(self):
        from data_provider.tushare_fundamental_adapter import _holder_changes

        previous = [dict(end_date="20260630", holder_name=str(i), hold_amount=100 + i)
                    for i in reversed(range(10))]
        current = [dict(end_date="20260930", holder_name=str(i), hold_amount=101 + i,
                        hold_change=1 if i < 8 else None) for i in range(10)]

        def calculate(prior):
            return _holder_changes(pd.DataFrame(current + prior))

        data, coverage = calculate(previous)
        self.assertEqual(data["top10_holder_change"], 10)
        self.assertEqual(coverage["derived"], 2)
        current[-1].update(holder_name="new", hold_amount=150)
        data, coverage = calculate(previous)
        self.assertNotIn("top10_holder_change", data)
        self.assertEqual(data["top10_total_shares_delta"], 50)
        self.assertEqual(data["known_holder_change_sum"], 9)
        self.assertEqual(coverage["entrants"], 1)
        self.assertEqual(coverage["known"], 9)
        for prior in ([], previous[:-1], previous[:-1] + [previous[0]]):
            data, coverage = calculate(prior)
            self.assertNotIn("top10_total_shares_delta", data)
            self.assertNotIn("top10_holder_change", data)
            self.assertEqual(coverage["entrants"], 0)
        current[-1]["hold_amount"] = float("nan")
        self.assertNotIn("top10_total_shares_delta", calculate(previous)[0])
        current[-1]["holder_name"] = current[0]["holder_name"]
        self.assertFalse(calculate(previous)[0])

    def test_tushare_priority_and_partial_fallback(self):
        from data_provider.tushare_fetcher import TushareFetcher

        fetcher = TushareFetcher.__new__(TushareFetcher)
        fetcher._api = object()
        manager = DataFetcherManager(fetchers=[fetcher])
        cfg = SimpleNamespace(enable_fundamental_pipeline=True, tushare_token="test", fundamental_cache_ttl_seconds=0,
                              fundamental_stage_timeout_seconds=8, fundamental_fetch_timeout_seconds=8,
                              fundamental_retry_max=1)
        common = dict(ts_code="000541.SZ", ann_date="20261028", end_date="20260930")
        rows = {
            "daily_basic": [dict(common, trade_date="20261221", pe_ttm=12, pb=1, total_mv=123, circ_mv=99)],
            "fina_indicator": [dict(common, or_yoy=0, netprofit_yoy=-2, roe=6, grossprofit_margin=9),
                               dict(common, ann_date="20261222", roe=100)],
            "income": [dict(common, report_type="1", revenue=55, n_income_attr_p=3)],
            "cashflow": [dict(common, end_date="20260630", report_type="1", n_cashflow_act=77)],
            "dividend": [dict(common, div_proc="实施", imp_ann_date="20261101",
                              ex_date="20261110", cash_div_tax=0.3)],
            "forecast": [dict(common, ts_code="600000.SH", type="wrong")],
            "top10_holders": [dict(common, holder_name=str(i), hold_change=i) for i in range(10)],
        }

        def query(api, **kwargs):
            if api == "express":
                raise TimeoutError()
            return pd.DataFrame(rows.get(api, []))

        backup = {"status": "partial", "growth": {"roe": 99},
                  "earnings": {"quick_report_summary": "backup"}, "institution": {}}
        block = {"status": "ok", "data": {}, "source_chain": [], "errors": []}
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(manager, "_get_market_today", return_value=date(2026, 12, 21)), \
                patch.object(fetcher, "_invoke_pro_api", side_effect=query), \
                patch.object(manager._fundamental_adapter, "get_fundamental_bundle", return_value=backup), \
                patch.object(manager, "get_capital_flow_context", return_value=block), \
                patch.object(manager, "get_dragon_tiger_context", return_value=block), \
                patch.object(manager, "get_board_context", return_value=block):
            result = manager.get_fundamental_context("000541.SZ", realtime_quote=SimpleNamespace(price=10))
            rows["top10_holders"][-1]["hold_change"] = None
            partial = manager.get_fundamental_context("000541.SZ", realtime_quote=SimpleNamespace(price=10))
            self.assertEqual(partial["coverage"]["institution"], "partial")
            self.assertEqual(partial["institution"]["holder_coverage"]["known"], 9)
            self.assertEqual(partial["institution"]["data"], {"known_holder_change_sum": 36})
        self.assertEqual(result["valuation"]["data"]["total_mv"], 1230000)
        self.assertEqual(result["growth"]["data"]["roe"], 6)
        self.assertEqual(result["growth"]["data"]["revenue_yoy"], 0)
        earnings = result["earnings"]["data"]
        self.assertNotIn("forecast_summary", earnings)
        self.assertEqual(earnings["quick_report_summary"], "backup")
        self.assertEqual(earnings["financial_report"]["revenue"], 55)
        self.assertIsNone(earnings["financial_report"]["operating_cash_flow"])
        self.assertEqual(earnings["dividend"]["ttm_dividend_yield_pct"], 3)
        self.assertEqual(result["institution"]["data"]["top10_holder_change"], 45)

    def test_denied_tushare_uses_quote_and_akshare_without_leaking_errors(self):
        from data_provider.tushare_fetcher import TushareFetcher

        fetcher = TushareFetcher.__new__(TushareFetcher)
        fetcher._api = object()
        manager = DataFetcherManager(fetchers=[fetcher])
        cfg = SimpleNamespace(enable_fundamental_pipeline=True, tushare_token="test",
                              fundamental_cache_ttl_seconds=0, fundamental_stage_timeout_seconds=8,
                              fundamental_fetch_timeout_seconds=8, fundamental_retry_max=1)
        quote = SimpleNamespace(pe_ratio=12, pb_ratio=1, total_mv=300, circ_mv=250)
        backup = {"status": "partial", "growth": {"roe": 7}, "source_chain": ["growth:akshare"]}
        block = {"status": "not_supported", "data": {}, "source_chain": [], "errors": []}
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(fetcher, "_invoke_pro_api", side_effect=RuntimeError("积分不足 private_detail")), \
                patch.object(manager._fundamental_adapter, "get_fundamental_bundle", return_value=backup), \
                patch.object(manager, "get_capital_flow_context", return_value=block), \
                patch.object(manager, "get_dragon_tiger_context", return_value=block), \
                patch.object(manager, "get_board_context", return_value=block):
            result = manager.get_fundamental_context("000541", realtime_quote=quote)
        self.assertEqual(result["valuation"]["data"]["total_mv"], 300)
        self.assertEqual(result["source_chain"][0]["provider"], "realtime_quote")
        self.assertEqual(result["growth"]["data"]["roe"], 7)
        self.assertEqual(result["growth"]["source_chain"][0]["provider"], "growth:akshare")
        self.assertIn("tushare.daily_basic: permission denied", result["errors"])
        self.assertNotIn("private_detail", str(result))

    def test_supplied_quote_is_reused_across_markets(self) -> None:
        cfg = SimpleNamespace(
            enable_fundamental_pipeline=True,
            fundamental_cache_ttl_seconds=0,
            fundamental_stage_timeout_seconds=1.0,
            fundamental_fetch_timeout_seconds=1.0,
            fundamental_retry_max=1,
        )
        quote = SimpleNamespace(pe_ratio=12, pb_ratio=0, total_mv=100, circ_mv=80)
        bundle = {"status": "not_supported", "growth": {}, "earnings": {}}
        block = {"status": "not_supported", "data": {}, "source_chain": [], "errors": []}
        for code in ("600519", "AAPL", "HK00700"):
            for supplied in (quote, None):
                with self.subTest(code=code, quote=supplied):
                    manager = DataFetcherManager(fetchers=[])
                    with patch("src.config.get_config", return_value=cfg), \
                            patch.object(manager, "get_realtime_quote") as fetch_quote, \
                            patch.object(manager._fundamental_adapter, "get_fundamental_bundle", return_value=bundle), \
                            patch.object(manager, "_fetch_offshore_fundamental_bundle",
                                         return_value=(bundle, None, 0, "yfinance")), \
                            patch.object(manager, "get_capital_flow_context", return_value=block) as flow, \
                            patch.object(manager, "get_dragon_tiger_context", return_value=block), \
                            patch.object(manager, "get_board_context", return_value=block):
                        ctx = manager.get_fundamental_context(code, realtime_quote=supplied)
                    fetch_quote.assert_not_called()
                    self.assertEqual(ctx["valuation"]["data"]["pe_ratio"], 12 if supplied else None)
                    self.assertEqual(ctx["valuation"]["data"]["pb_ratio"], 0 if supplied else None)
                    if code == "600519":
                        self.assertGreater(flow.call_args.kwargs["budget_seconds"], 0)

    def test_slow_duplicate_quote_can_exhaust_budget_but_reuse_preserves_flow(self) -> None:
        cfg = SimpleNamespace(
            enable_fundamental_pipeline=True, fundamental_cache_ttl_seconds=0,
            fundamental_stage_timeout_seconds=1.0, fundamental_fetch_timeout_seconds=1.0,
            fundamental_retry_max=1,
        )
        budgets = []
        bundle = {"status": "not_supported", "growth": {}, "earnings": {}}
        block = {"status": "not_supported", "data": {}, "source_chain": [], "errors": []}
        for reuse in (False, True):
            manager = DataFetcherManager(fetchers=[])
            run = manager._run_with_retry

            def timed_run(fn, timeout, label, **kwargs):
                if label == "fundamental_valuation":
                    return None, "fundamental_valuation timeout", 1000
                return run(fn, timeout, label, **kwargs)

            with patch("src.config.get_config", return_value=cfg), \
                    patch.object(manager, "_run_with_retry", side_effect=timed_run), \
                    patch.object(manager._fundamental_adapter, "get_fundamental_bundle", return_value=bundle) as fetch_bundle, \
                    patch.object(manager, "get_capital_flow_context", return_value=block) as flow, \
                    patch.object(manager, "get_dragon_tiger_context", return_value=block), \
                    patch.object(manager, "get_board_context", return_value=block):
                manager.get_fundamental_context("600519", **({"realtime_quote": None} if reuse else {}))
            budgets.append(flow.call_args.kwargs["budget_seconds"])
            self.assertEqual(fetch_bundle.call_count, int(reuse))
        self.assertEqual(budgets[0], 0)
        self.assertGreater(budgets[1], 0)

    def test_not_supported_builder_uses_existing_fundamental_schema(self) -> None:
        manager = DataFetcherManager(fetchers=[])

        context = manager.build_not_supported_fundamental_context(
            "sh000016", "index target: fundamental modules skipped"
        )

        self.assertEqual(context["status"], "not_supported")
        self.assertTrue(context["coverage"])
        self.assertTrue(
            all(status == "not_supported" for status in context["coverage"].values())
        )
        self.assertEqual(
            context["errors"], ["index target: fundamental modules skipped"]
        )

    def test_offshore_market_returns_not_supported_when_adapter_empty(self) -> None:
        """When yfinance adapter has no data, offshore (US/HK) status is not_supported.

        capital_flow / dragon_tiger / boards stay not_supported regardless of
        adapter outcome since yfinance has no equivalent feed for those blocks.
        """
        manager = DataFetcherManager(fetchers=[])
        cfg = SimpleNamespace(
            enable_fundamental_pipeline=True,
            fundamental_cache_ttl_seconds=0,
            fundamental_stage_timeout_seconds=1.5,
            fundamental_fetch_timeout_seconds=0.8,
            fundamental_retry_max=1,
        )
        empty_bundle = {
            "status": "not_supported",
            "growth": {},
            "earnings": {},
            "belong_boards": [],
            "source_chain": [],
            "errors": [],
        }
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(manager, "get_realtime_quote", return_value=None), \
                patch(
                    "data_provider.yfinance_fundamental_adapter.YfinanceFundamentalAdapter.get_fundamental_bundle",
                    return_value=empty_bundle,
                ):
            ctx = manager.get_fundamental_context("AAPL")
        self.assertEqual(ctx["market"], "us")
        self.assertEqual(ctx["status"], "not_supported")
        self.assertEqual(ctx["coverage"].get("growth"), "not_supported")
        self.assertEqual(ctx["coverage"].get("earnings"), "not_supported")
        self.assertEqual(ctx["coverage"].get("capital_flow"), "not_supported")
        self.assertEqual(ctx["coverage"].get("dragon_tiger"), "not_supported")
        self.assertEqual(ctx["coverage"].get("boards"), "not_supported")
        self.assertEqual(ctx.get("belong_boards"), [])

    def test_offshore_market_populates_blocks_when_adapter_has_data(self) -> None:
        """US/HK fundamental context surfaces yfinance bundle into growth/earnings/belong_boards."""
        manager = DataFetcherManager(fetchers=[])
        cfg = SimpleNamespace(
            enable_fundamental_pipeline=True,
            fundamental_cache_ttl_seconds=0,
            fundamental_stage_timeout_seconds=2.0,
            fundamental_fetch_timeout_seconds=1.5,
            fundamental_retry_max=1,
        )
        quote = SimpleNamespace(
            pe_ratio=32.5,
            pb_ratio=58.2,
            total_mv=3.4e12,
            circ_mv=3.4e12,
            source=SimpleNamespace(value="longbridge"),
        )
        bundle = {
            "status": "partial",
            "growth": {
                "revenue_yoy": 16.5,
                "net_profit_yoy": 19.3,
                "roe": 141.4,
                "gross_margin": 47.8,
            },
            "earnings": {
                "financial_report": {
                    "report_date": "2026-03-31",
                    "revenue": 1.11e11,
                    "net_profit_parent": 2.95e10,
                    "operating_cash_flow": 2.87e10,
                    "roe": 141.4,
                    "currency": "USD",
                },
                "dividend": {
                    "events": [{
                        "event_date": "2026-05-11",
                        "ex_dividend_date": "2026-05-11",
                        "cash_dividend_per_share": 0.27,
                        "is_pre_tax": True,
                    }],
                    "ttm_event_count": 4,
                    "ttm_cash_dividend_per_share": 1.05,
                    "ttm_dividend_yield_pct": 0.36,
                },
            },
            "belong_boards": [
                {"name": "Technology", "type": "行业"},
                {"name": "Consumer Electronics", "type": "概念"},
            ],
            "source_chain": ["growth:yfinance.info"],
            "errors": [],
        }
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(manager, "get_realtime_quote", return_value=quote), \
                patch(
                    "data_provider.yfinance_fundamental_adapter.YfinanceFundamentalAdapter.get_fundamental_bundle",
                    return_value=bundle,
                ):
            ctx = manager.get_fundamental_context("AAPL")
        self.assertEqual(ctx["market"], "us")
        # Offshore status considers valuation/growth/earnings plus any populated
        # capital_flow / boards blocks; "ok" when the populated blocks are ok.
        self.assertEqual(ctx["status"], "ok")
        self.assertEqual(ctx["coverage"].get("growth"), "ok")
        self.assertEqual(ctx["coverage"].get("earnings"), "ok")
        self.assertEqual(ctx["coverage"].get("capital_flow"), "not_supported")
        # belong_boards from the bundle surface the boards block (was hard-coded
        # not_supported before the Futu integration made it data-driven).
        self.assertEqual(ctx["coverage"].get("boards"), "ok")
        growth_data = ctx["growth"].get("data") or {}
        self.assertEqual(growth_data.get("revenue_yoy"), 16.5)
        self.assertEqual(growth_data.get("roe"), 141.4)
        financial_report = (ctx["earnings"].get("data") or {}).get("financial_report") or {}
        self.assertEqual(financial_report.get("currency"), "USD")
        self.assertEqual(financial_report.get("revenue"), 1.11e11)
        dividend = (ctx["earnings"].get("data") or {}).get("dividend") or {}
        self.assertEqual(dividend.get("ttm_cash_dividend_per_share"), 1.05)
        self.assertEqual(dividend.get("ttm_dividend_yield_pct"), 0.36)
        self.assertEqual(ctx.get("belong_boards"), [
            {"name": "Technology", "type": "行业"},
            {"name": "Consumer Electronics", "type": "概念"},
        ])

    def test_etf_market_downgrades_to_partial_or_not_supported(self) -> None:
        manager = DataFetcherManager(fetchers=[])
        cfg = SimpleNamespace(
            enable_fundamental_pipeline=True,
            fundamental_cache_ttl_seconds=120,
            fundamental_stage_timeout_seconds=1.5,
            fundamental_fetch_timeout_seconds=0.8,
            fundamental_retry_max=1,
        )
        quote = SimpleNamespace(
            pe_ratio=None,
            pb_ratio=None,
            total_mv=5.0e10,
            circ_mv=4.0e10,
            source=SimpleNamespace(value="tencent"),
        )
        # Mock get_fundamental_bundle so growth/earnings/institution are not_supported (no network).
        bundle = {
            "status": "not_supported",
            "growth": {},
            "earnings": {},
            "institution": {},
            "source_chain": [],
            "errors": [],
        }
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(manager, "get_realtime_quote", return_value=quote), \
                patch(
                    "data_provider.fundamental_adapter.AkshareFundamentalAdapter.get_fundamental_bundle",
                    return_value=bundle,
                ):
            ctx = manager.get_fundamental_context("159915")
        self.assertEqual(ctx["market"], "cn")
        self.assertIn(ctx["status"], ("partial", "not_supported"))
        self.assertEqual(ctx["coverage"].get("valuation"), "ok")
        self.assertEqual(ctx["coverage"].get("growth"), "not_supported")
        self.assertEqual(ctx["coverage"].get("earnings"), "not_supported")
        self.assertEqual(ctx["coverage"].get("institution"), "not_supported")
        self.assertEqual(ctx["coverage"].get("capital_flow"), "not_supported")
        self.assertEqual(ctx["coverage"].get("dragon_tiger"), "not_supported")
        self.assertEqual(ctx["coverage"].get("boards"), "not_supported")

        result = AnalysisResult(
            code="159915.SZ",
            name="创业板ETF",
            sentiment_score=85,
            trend_prediction="看多",
            operation_advice="买入",
            decision_type="buy",
        )
        stabilize_decision_with_structure(result, fundamental_context=ctx)
        self.assertEqual(result.decision_type, "buy")
        self.assertEqual(result.operation_advice, "买入")
        self.assertEqual(result.sentiment_score, 85)
        self.assertFalse(result.dashboard["decision_stability"]["applied"])
        self.assertNotIn("reason", result.dashboard["decision_stability"])

    def test_sector_rankings_use_ordered_fallback(self) -> None:
        akshare = _DummyFetcher("AkshareFetcher", priority=5, rankings=None)
        tushare = _DummyFetcher(
            "TushareFetcher",
            priority=1,
            rankings=([{"name": "半导体", "change_pct": 1.0}], [{"name": "消费", "change_pct": -1.0}]),
        )
        efinance = _DummyFetcher(
            "EfinanceFetcher",
            priority=0,
            rankings=([{"name": "地产", "change_pct": 2.0}], [{"name": "煤炭", "change_pct": -2.0}]),
        )
        manager = DataFetcherManager(fetchers=[efinance, tushare, akshare])
        top, bottom = manager.get_sector_rankings(1)
        self.assertEqual(top[0]["name"], "地产")
        self.assertEqual(bottom[0]["name"], "煤炭")

    def test_fundamental_context_aggregates_blocks(self) -> None:
        manager = DataFetcherManager(fetchers=[])
        cfg = SimpleNamespace(
            enable_fundamental_pipeline=True,
            fundamental_cache_ttl_seconds=120,
            fundamental_stage_timeout_seconds=1.5,
            fundamental_fetch_timeout_seconds=0.8,
            fundamental_retry_max=1,
        )
        quote = SimpleNamespace(
            pe_ratio=12.3,
            pb_ratio=2.1,
            total_mv=1.0e11,
            circ_mv=7.0e10,
            source=SimpleNamespace(value="tencent"),
        )
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(manager, "get_realtime_quote", return_value=quote), \
                patch("data_provider.fundamental_adapter.AkshareFundamentalAdapter.get_fundamental_bundle", return_value={
                    "growth": {"revenue_yoy": 10.1, "net_profit_yoy": 8.5},
                    "earnings": {"forecast_summary": "预增"},
                    "institution": {"institution_holding_change": 1.2},
                    "source_chain": ["growth:akshare"],
                    "errors": [],
                }), \
                patch.object(manager, "get_capital_flow_context", return_value={"status": "partial", "source_chain": []}), \
                patch.object(manager, "get_dragon_tiger_context", return_value={"status": "partial", "source_chain": []}), \
                patch.object(manager, "get_board_context", return_value={"status": "partial", "source_chain": []}):
            ctx = manager.get_fundamental_context("600519", budget_seconds=1.5)
        self.assertEqual(ctx["market"], "cn")
        self.assertIn("valuation", ctx)
        self.assertIn("growth", ctx)
        self.assertIn("capital_flow", ctx)
        self.assertIn("dragon_tiger", ctx)

    def test_fundamental_context_derives_ttm_dividend_yield_from_quote_price(self) -> None:
        manager = DataFetcherManager(fetchers=[])
        cfg = SimpleNamespace(
            enable_fundamental_pipeline=True,
            fundamental_cache_ttl_seconds=120,
            fundamental_stage_timeout_seconds=1.5,
            fundamental_fetch_timeout_seconds=0.8,
            fundamental_retry_max=1,
        )
        quote = SimpleNamespace(
            price=50.0,
            pe_ratio=12.3,
            pb_ratio=2.1,
            total_mv=1.0e11,
            circ_mv=7.0e10,
            source=SimpleNamespace(value="tencent"),
        )
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(manager, "get_realtime_quote", return_value=quote), \
                patch("data_provider.fundamental_adapter.AkshareFundamentalAdapter.get_fundamental_bundle", return_value={
                    "status": "partial",
                    "growth": {},
                    "earnings": {
                        "dividend": {
                            "ttm_cash_dividend_per_share": 2.5,
                            "ttm_event_count": 1,
                            "events": [{"event_date": "2026-01-01", "cash_dividend_per_share": 2.5}],
                        }
                    },
                    "institution": {},
                    "source_chain": [],
                    "errors": [],
                }), \
                patch.object(manager, "get_capital_flow_context", return_value={"status": "not_supported", "source_chain": []}), \
                patch.object(manager, "get_dragon_tiger_context", return_value={"status": "not_supported", "source_chain": []}), \
                patch.object(manager, "get_board_context", return_value={"status": "not_supported", "source_chain": []}):
            ctx = manager.get_fundamental_context("600519", budget_seconds=1.5)

        dividend_payload = ctx["earnings"]["data"]["dividend"]
        self.assertAlmostEqual(dividend_payload["ttm_dividend_yield_pct"], 5.0, places=6)
        self.assertIn("yield_formula", dividend_payload)

    def test_fundamental_context_dividend_yield_keeps_null_when_price_invalid(self) -> None:
        manager = DataFetcherManager(fetchers=[])
        cfg = SimpleNamespace(
            enable_fundamental_pipeline=True,
            fundamental_cache_ttl_seconds=120,
            fundamental_stage_timeout_seconds=1.5,
            fundamental_fetch_timeout_seconds=0.8,
            fundamental_retry_max=1,
        )
        quote = SimpleNamespace(
            price=None,
            pe_ratio=12.3,
            pb_ratio=2.1,
            total_mv=1.0e11,
            circ_mv=7.0e10,
            source=SimpleNamespace(value="tencent"),
        )
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(manager, "get_realtime_quote", return_value=quote), \
                patch("data_provider.fundamental_adapter.AkshareFundamentalAdapter.get_fundamental_bundle", return_value={
                    "status": "partial",
                    "growth": {},
                    "earnings": {
                        "dividend": {
                            "ttm_cash_dividend_per_share": 1.2,
                            "events": [{"event_date": "2026-01-01", "cash_dividend_per_share": 1.2}],
                        }
                    },
                    "institution": {},
                    "source_chain": [],
                    "errors": [],
                }), \
                patch.object(manager, "get_capital_flow_context", return_value={"status": "not_supported", "source_chain": []}), \
                patch.object(manager, "get_dragon_tiger_context", return_value={"status": "not_supported", "source_chain": []}), \
                patch.object(manager, "get_board_context", return_value={"status": "not_supported", "source_chain": []}):
            ctx = manager.get_fundamental_context("600519", budget_seconds=1.5)

        dividend_payload = ctx["earnings"]["data"]["dividend"]
        self.assertIsNone(dividend_payload.get("ttm_dividend_yield_pct"))
        self.assertIn("invalid_price_for_ttm_dividend_yield", ctx["earnings"]["errors"])

    def test_non_etf_board_budget_not_forced_to_zero(self) -> None:
        manager = DataFetcherManager(fetchers=[])
        cfg = SimpleNamespace(
            enable_fundamental_pipeline=True,
            fundamental_cache_ttl_seconds=120,
            fundamental_stage_timeout_seconds=1.5,
            fundamental_fetch_timeout_seconds=0.8,
            fundamental_retry_max=1,
        )
        quote = SimpleNamespace(
            pe_ratio=12.3,
            pb_ratio=2.1,
            total_mv=1.0e11,
            circ_mv=7.0e10,
            source=SimpleNamespace(value="tencent"),
        )
        bundle = {
            "status": "not_supported",
            "growth": {},
            "earnings": {},
            "institution": {},
            "source_chain": [],
            "errors": [],
        }
        budgets = {}

        def _capital_flow_side_effect(_stock_code: str, budget_seconds: float = 0.0):
            budgets["capital_flow"] = budget_seconds
            return {"status": "not_supported", "source_chain": [], "errors": [], "data": {}}

        def _dragon_tiger_side_effect(_stock_code: str, budget_seconds: float = 0.0):
            budgets["dragon_tiger"] = budget_seconds
            return {"status": "not_supported", "source_chain": [], "errors": [], "data": {}}

        def _boards_side_effect(_stock_code: str, budget_seconds: float = 0.0):
            budgets["boards"] = budget_seconds
            return {"status": "not_supported", "source_chain": [], "errors": [], "data": {}}

        with patch("src.config.get_config", return_value=cfg), \
                patch.object(manager, "get_realtime_quote", return_value=quote), \
                patch(
                    "data_provider.fundamental_adapter.AkshareFundamentalAdapter.get_fundamental_bundle",
                    return_value=bundle,
                ), \
                patch.object(manager, "get_capital_flow_context", side_effect=_capital_flow_side_effect), \
                patch.object(manager, "get_dragon_tiger_context", side_effect=_dragon_tiger_side_effect), \
                patch.object(manager, "get_board_context", side_effect=_boards_side_effect):
            manager.get_fundamental_context("600519")

        self.assertGreater(budgets.get("capital_flow", 0.0), 0.0)
        self.assertGreater(budgets.get("dragon_tiger", 0.0), 0.0)
        self.assertGreater(budgets.get("boards", 0.0), 0.0)

    def test_run_with_timeout_limits_hanging_workers(self) -> None:
        manager = DataFetcherManager(fetchers=[])
        manager._fundamental_timeout_slots = BoundedSemaphore(1)

        unblock = Event()

        def _hanging_task():
            unblock.wait(timeout=0.5)
            return 1

        try:
            result, err, _ = manager._run_with_timeout(_hanging_task, 0.01, "hang")
            self.assertIsNone(result)
            self.assertIn("timeout", err or "")

            result2, err2, _ = manager._run_with_timeout(_hanging_task, 0.01, "hang")
            self.assertIsNone(result2)
            self.assertIn("worker pool exhausted", err2 or "")
        finally:
            unblock.set()
            time.sleep(0.02)

    def test_timeout_pool_rejection_records_elapsed_not_budget(self) -> None:
        manager = DataFetcherManager(fetchers=[])
        manager._fundamental_timeout_slots = BoundedSemaphore(1)
        manager._fundamental_timeout_slots.acquire()
        with patch("data_provider.base.time.monotonic", side_effect=[10.0, 10.037]):
            result, error, duration = manager._run_with_timeout(lambda: 1, 20, "busy")
        self.assertIsNone(result)
        self.assertIn("worker pool exhausted", error)
        self.assertEqual(duration, 37)

    def test_timeout_records_measured_wait_and_releases_slot_after_completion(self) -> None:
        manager = DataFetcherManager(fetchers=[])
        manager._fundamental_timeout_slots = BoundedSemaphore(1)
        unblock = Event()
        finished = Event()

        def task():
            unblock.wait(timeout=1)
            finished.set()

        try:
            with patch("data_provider.base.time.monotonic", side_effect=[10.0, 10.037]):
                result, error, duration = manager._run_with_timeout(task, 0.001, "blocked")
            self.assertIsNone(result)
            self.assertEqual(error, "blocked timeout")
            self.assertEqual(duration, 37)
        finally:
            unblock.set()
            self.assertTrue(finished.wait(timeout=1))

    def test_completed_tasks_use_monotonic_elapsed(self) -> None:
        manager = DataFetcherManager(fetchers=[])
        for task, expected in ((lambda: 7, 7), (lambda: int("invalid"), None)):
            with patch("data_provider.base.time.monotonic", side_effect=[10.0, 10.037]):
                result, error, duration = manager._run_with_timeout(task, 20, "completed")
            self.assertEqual(result, expected)
            self.assertEqual(duration, 37)
            self.assertEqual(error is None, expected is not None)

    def test_infer_block_status_treats_all_null_payload_as_non_ok(self) -> None:
        self.assertEqual(
            DataFetcherManager._infer_block_status(
                {"revenue_yoy": None, "net_profit_yoy": None, "summary": ""},
                "partial",
            ),
            "partial",
        )
        self.assertEqual(
            DataFetcherManager._infer_block_status(
                {"revenue_yoy": None, "net_profit_yoy": None},
                "not_supported",
            ),
            "not_supported",
        )
        self.assertEqual(
            DataFetcherManager._infer_block_status(
                {"revenue_yoy": 0.0},
                "partial",
            ),
            "ok",
        )

    def test_valuation_all_none_fields_should_not_be_ok(self) -> None:
        manager = DataFetcherManager(fetchers=[])
        cfg = SimpleNamespace(
            enable_fundamental_pipeline=True,
            fundamental_cache_ttl_seconds=120,
            fundamental_stage_timeout_seconds=1.5,
            fundamental_fetch_timeout_seconds=0.8,
            fundamental_retry_max=1,
        )
        quote = SimpleNamespace(
            pe_ratio=None,
            pb_ratio=None,
            total_mv=None,
            circ_mv=None,
            source=SimpleNamespace(value="tencent"),
        )
        bundle = {
            "status": "not_supported",
            "growth": {},
            "earnings": {},
            "institution": {},
            "source_chain": [],
            "errors": [],
        }
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(manager, "get_realtime_quote", return_value=quote), \
                patch.object(manager, "get_capital_flow_context", return_value={"status": "not_supported"}), \
                patch.object(manager, "get_dragon_tiger_context", return_value={"status": "not_supported"}), \
                patch.object(manager, "get_board_context", return_value={"status": "not_supported"}), \
                patch(
                    "data_provider.fundamental_adapter.AkshareFundamentalAdapter.get_fundamental_bundle",
                    return_value=bundle,
                ):
            ctx = manager.get_fundamental_context("600519")

        self.assertEqual(ctx["coverage"].get("valuation"), "partial")

    def test_fundamental_cache_key_isolated_by_budget_bucket(self) -> None:
        manager = DataFetcherManager(fetchers=[])
        key_default = manager._get_fundamental_cache_key("600519")
        key_low = manager._get_fundamental_cache_key("600519", 0.4)
        key_high = manager._get_fundamental_cache_key("600519", 1.5)

        self.assertNotEqual(key_default, key_low)
        self.assertNotEqual(key_low, key_high)
        self.assertIn("budget=", key_low)

    def test_board_context_empty_rankings_mark_failed(self) -> None:
        manager = DataFetcherManager(fetchers=[])
        cfg = SimpleNamespace(
            enable_fundamental_pipeline=True,
            fundamental_cache_ttl_seconds=120,
            fundamental_stage_timeout_seconds=1.5,
            fundamental_fetch_timeout_seconds=0.8,
            fundamental_retry_max=1,
        )
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(manager, "_get_sector_rankings_with_meta", return_value=([], [], [], "all failed")):
            ctx = manager.get_board_context("600519", budget_seconds=0.5)
        self.assertEqual(ctx["status"], "failed")
        self.assertEqual(ctx["data"], {})

    def test_capital_flow_not_supported_status(self) -> None:
        manager = DataFetcherManager(fetchers=[])
        cfg = SimpleNamespace(
            enable_fundamental_pipeline=True,
            fundamental_cache_ttl_seconds=120,
            fundamental_stage_timeout_seconds=1.5,
            fundamental_fetch_timeout_seconds=0.8,
            fundamental_retry_max=1,
        )
        with patch("src.config.get_config", return_value=cfg), \
                patch(
                    "data_provider.fundamental_adapter.AkshareFundamentalAdapter.get_capital_flow",
                    return_value={
                        "status": "not_supported",
                        "stock_flow": {},
                        "sector_rankings": {"top": [], "bottom": []},
                        "source_chain": [],
                        "errors": [],
                    },
                ):
            ctx = manager.get_capital_flow_context("600519", budget_seconds=0.5)
        self.assertEqual(ctx["status"], "not_supported")

    def test_get_belong_boards_from_capability_probe(self) -> None:
        fetcher = _DummyBoardFetcher(
            "EfinanceFetcher",
            priority=0,
            boards=[{"name": "白酒"}, {"board_name": "消费"}],
        )
        manager = DataFetcherManager(fetchers=[fetcher])
        boards = manager.get_belong_boards("600519")
        self.assertEqual(len(boards), 2)
        self.assertEqual(boards[0]["name"], "白酒")
        self.assertEqual(boards[1]["name"], "消费")

    def test_get_belong_boards_preserves_cn_code_and_type_fields(self) -> None:
        fetcher = _DummyBoardFetcher(
            "EfinanceFetcher",
            priority=0,
            boards=[
                {"板块名称": "白酒", "板块代码": "BK0815", "板块类型": "行业"},
                {"板块": "消费", "代码": "BK0475", "类别": "概念"},
            ],
        )
        manager = DataFetcherManager(fetchers=[fetcher])
        boards = manager.get_belong_boards("600519")
        self.assertEqual(len(boards), 2)
        self.assertEqual(
            boards[0],
            {"name": "白酒", "code": "BK0815", "type": "行业"},
        )
        self.assertEqual(
            boards[1],
            {"name": "消费", "code": "BK0475", "type": "概念"},
        )

    def test_get_belong_boards_supports_extended_name_aliases_in_dict_payload(self) -> None:
        fetcher = _DummyBoardFetcher(
            "EfinanceFetcher",
            priority=0,
            boards=[
                {"所属板块": "新能源"},
                {"板块名": "半导体"},
                {"industry": "医药"},
                {"行业": "算力"},
            ],
        )
        manager = DataFetcherManager(fetchers=[fetcher])
        boards = manager.get_belong_boards("600519")
        self.assertEqual(
            boards,
            [
                {"name": "新能源"},
                {"name": "半导体"},
                {"name": "医药"},
                {"name": "算力"},
            ],
        )

    def test_missing_value_helpers_keep_common_null_compatibility(self) -> None:
        for value in (None, np.nan, "", "  ", "null", "NaN", " n/a "):
            self.assertTrue(DataFetcherManager._is_missing_board_value(value))
        self.assertFalse(DataFetcherManager._is_missing_board_value("白酒"))
        self.assertFalse(DataFetcherManager._has_meaningful_payload(np.array([None, np.nan])))
        self.assertTrue(DataFetcherManager._has_meaningful_payload(np.array([None, "白酒"])))

    def test_missing_value_helpers_log_expected_pd_isna_fallback(self) -> None:
        sentinel = object()
        with patch("data_provider.base.pd.isna", side_effect=ValueError("ambiguous")):
            with self.assertLogs("data_provider.base", level="DEBUG") as logs:
                self.assertFalse(DataFetcherManager._is_missing_board_value(sentinel))
                self.assertTrue(DataFetcherManager._has_meaningful_payload(sentinel))

        joined_logs = "\n".join(logs.output)
        self.assertIn("[board_value] pd.isna fallback", joined_logs)
        self.assertIn("[fundamental_payload] pd.isna fallback", joined_logs)

    def test_missing_value_helpers_propagate_array_protocol_pd_isna_errors(self) -> None:
        class _ArrayProtocolErrorPayload:
            def __array__(self):
                raise ValueError("boom")

        payload = _ArrayProtocolErrorPayload()
        with self.assertRaises(ValueError):
            DataFetcherManager._is_missing_board_value(payload)
        with self.assertRaises(ValueError):
            DataFetcherManager._has_meaningful_payload(payload)

    def test_missing_value_helpers_propagate_unexpected_pd_isna_errors(self) -> None:
        sentinel = object()
        with patch("data_provider.base.pd.isna", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                DataFetcherManager._is_missing_board_value(sentinel)
            with self.assertRaises(RuntimeError):
                DataFetcherManager._has_meaningful_payload(sentinel)

    def test_upcoming_ex_dividend_preserved_in_context_without_inflating_ttm_yield(self) -> None:
        from datetime import datetime, timedelta
        import pandas as pd
        from data_provider.fundamental_adapter import _build_dividend_payload
        from src.analysis_context_pack_prompt import format_analysis_context_pack_prompt_section
        from src.services.analysis_context_builder import (
            AnalysisContextBuilder,
            PipelineAnalysisArtifacts,
        )

        now_date = datetime.now().date()
        past_ex = (now_date - timedelta(days=90)).isoformat()
        tomorrow_ex = (now_date + timedelta(days=1)).isoformat()
        dividend_df = pd.DataFrame(
            {
                "股票代码": ["600519", "600519"],
                "除息日": [past_ex, tomorrow_ex],
                "分配方案": ["10派10元(含税)", "10派30元(含税)"],
            }
        )
        div_payload = _build_dividend_payload(
            dividend_df, stock_code="600519", reference_date=now_date
        )

        manager = DataFetcherManager(fetchers=[])
        cfg = SimpleNamespace(
            enable_fundamental_pipeline=True,
            fundamental_cache_ttl_seconds=0,
            fundamental_stage_timeout_seconds=1.5,
            fundamental_fetch_timeout_seconds=0.8,
            fundamental_retry_max=1,
        )
        quote = SimpleNamespace(
            price=100.0,
            pe_ratio=20.0,
            pb_ratio=5.0,
            total_mv=1.0e12,
            circ_mv=1.0e12,
            source=SimpleNamespace(value="tencent"),
        )
        empty_block = {"status": "not_supported", "source_chain": []}
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(manager, "get_realtime_quote", return_value=quote), \
                patch(
                    "data_provider.fundamental_adapter.AkshareFundamentalAdapter.get_fundamental_bundle",
                    return_value={
                        "status": "partial",
                        "growth": {},
                        "earnings": {"dividend": div_payload},
                        "institution": {},
                        "source_chain": ["dividend:stock_fhps_detail_em"],
                        "errors": [],
                    },
                ), \
                patch.object(manager, "get_capital_flow_context", return_value=empty_block), \
                patch.object(manager, "get_dragon_tiger_context", return_value=empty_block), \
                patch.object(manager, "get_board_context", return_value=empty_block):
            ctx = manager.get_fundamental_context("600519", budget_seconds=1.5)

        enriched_div = ctx["earnings"]["data"]["dividend"]
        # Historical TTM counts ONLY the 1.0/share past dividend -> 1.0% yield at price=100
        # (NOT 4.0% from prematurely adding tomorrow's 3.0/share dividend).
        self.assertAlmostEqual(enriched_div["ttm_cash_dividend_per_share"], 1.0, places=6)
        self.assertAlmostEqual(enriched_div["ttm_dividend_yield_pct"], 1.0, places=6)
        self.assertEqual(enriched_div["next_ex_dividend_date"], tomorrow_ex)
        self.assertEqual(enriched_div["days_until_ex_dividend"], 1)
        self.assertEqual(len(enriched_div["upcoming_events"]), 1)

        pack = AnalysisContextBuilder.build(
            PipelineAnalysisArtifacts(
                code="600519",
                stock_name="贵州茅台",
                market="cn",
                phase={"market": "cn", "phase": "postmarket"},
                base_context={
                    "date": now_date.isoformat(),
                    "today": {"close": 100.0},
                    "yesterday": {"close": 99.0},
                },
                enhanced_context={"today": {"close": 100.0}},
                realtime_quote={"price": 100.0, "source": "tencent"},
                trend_result={"trend_status": "多头排列"},
                chip_data={"source": "akshare", "date": now_date.isoformat()},
                fundamental_context=ctx,
                news_context="分红实施公告",
                news_result_count=1,
                metadata={"trigger_source": "api"},
            )
        )
        fundamentals_block = pack.blocks["fundamentals"]
        self.assertIn("upcoming_dividends", fundamentals_block.items)
        self.assertEqual(
            fundamentals_block.items["upcoming_dividends"].value["next_ex_dividend_date"],
            tomorrow_ex,
        )
        self.assertEqual(
            fundamentals_block.items["upcoming_dividends"].value["days_until_ex_dividend"],
            1,
        )
        prompt_zh = format_analysis_context_pack_prompt_section(pack, report_language="zh")
        prompt_en = format_analysis_context_pack_prompt_section(pack, report_language="en")
        self.assertIn(f"upcoming_ex_dividend:{tomorrow_ex}(T+1d)", prompt_zh)
        self.assertIn(f"upcoming_ex_dividend:{tomorrow_ex}(T+1d)", prompt_en)

    def test_real_adapter_eastmoney_schema_and_market_date_cache_rollover(self) -> None:
        from datetime import date
        import pandas as pd
        from src.services.analysis_context_builder import (
            AnalysisContextBuilder,
            PipelineAnalysisArtifacts,
        )

        # Real Eastmoney stock_fhps_detail_em column schema — runs through the REAL
        # AkshareFundamentalAdapter.get_fundamental_bundle (no adapter mock!).
        em_df = pd.DataFrame(
            {
                "报告期": [date(2026, 6, 30), date(2026, 9, 30)],
                "现金分红-现金分红比例": [10.0, 30.0],
                "现金分红-现金分红比例描述": ["10派10元(含税)", "10派30元(含税)"],
                "股权登记日": [date(2026, 8, 31), date(2026, 12, 6)],
                "除权除息日": [date(2026, 9, 1), date(2026, 12, 7)],
                "方案进度": ["实施分配", "实施分配"],
                "最新公告日期": [date(2026, 8, 25), date(2026, 12, 1)],
            }
        )
        fake_ak = SimpleNamespace(stock_fhps_detail_em=lambda symbol: em_df)

        manager = DataFetcherManager(fetchers=[])
        cfg = SimpleNamespace(
            enable_fundamental_pipeline=True,
            fundamental_cache_ttl_seconds=600,
            fundamental_cache_max_entries=64,
            fundamental_stage_timeout_seconds=1.5,
            fundamental_fetch_timeout_seconds=0.8,
            fundamental_retry_max=1,
        )
        quote = SimpleNamespace(
            price=100.0,
            pe_ratio=20.0,
            pb_ratio=5.0,
            total_mv=1.0e12,
            circ_mv=1.0e12,
            source=SimpleNamespace(value="tencent"),
        )
        empty_block = {"status": "not_supported", "source_chain": []}

        # Day 1 (Asia/Shanghai = 2026-12-06, e.g. 23:55 CST): 2026-12-07 is T+1 upcoming
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(manager, "_get_market_today", return_value=date(2026, 12, 6)), \
                patch.object(manager, "get_realtime_quote", return_value=quote), \
                patch.object(manager, "get_capital_flow_context", return_value=empty_block), \
                patch.object(manager, "get_dragon_tiger_context", return_value=empty_block), \
                patch.object(manager, "get_board_context", return_value=empty_block), \
                patch.dict(sys.modules, {"akshare": fake_ak}):
            ctx_day1 = manager.get_fundamental_context("600519", budget_seconds=1.5)

        div_day1 = ctx_day1["earnings"]["data"]["dividend"]
        self.assertEqual(div_day1["as_of"], "2026-12-06")
        self.assertEqual(div_day1["ttm_event_count"], 1)
        self.assertAlmostEqual(div_day1["ttm_cash_dividend_per_share"], 1.0, places=6)
        self.assertAlmostEqual(div_day1["ttm_dividend_yield_pct"], 1.0, places=6)
        self.assertEqual(div_day1["next_ex_dividend_date"], "2026-12-07")
        self.assertEqual(div_day1["days_until_ex_dividend"], 1)

        # Day 2 (Asia/Shanghai = 2026-12-07, e.g. 00:05 CST, STILL inside 600s cache TTL!):
        # Cache key includes market_date so stale T+1 cache entry is NOT reused.
        with patch("src.config.get_config", return_value=cfg), \
                patch.object(manager, "_get_market_today", return_value=date(2026, 12, 7)), \
                patch.object(manager, "get_realtime_quote", return_value=quote), \
                patch.object(manager, "get_capital_flow_context", return_value=empty_block), \
                patch.object(manager, "get_dragon_tiger_context", return_value=empty_block), \
                patch.object(manager, "get_board_context", return_value=empty_block), \
                patch.dict(sys.modules, {"akshare": fake_ak}):
            ctx_day2 = manager.get_fundamental_context("600519", budget_seconds=1.5)

        div_day2 = ctx_day2["earnings"]["data"]["dividend"]
        self.assertEqual(div_day2["as_of"], "2026-12-07")
        self.assertEqual(div_day2["upcoming_events"], [])
        self.assertIsNone(div_day2["next_ex_dividend_date"])
        self.assertIsNone(div_day2["days_until_ex_dividend"])
        self.assertEqual(div_day2["ttm_event_count"], 2)
        self.assertAlmostEqual(div_day2["ttm_cash_dividend_per_share"], 4.0, places=6)
        self.assertAlmostEqual(div_day2["ttm_dividend_yield_pct"], 4.0, places=6)

        pack_day2 = AnalysisContextBuilder.build(
            PipelineAnalysisArtifacts(
                code="600519",
                stock_name="贵州茅台",
                market="cn",
                phase={"market": "cn", "phase": "premarket", "session_date": "2026-12-07"},
                base_context={"date": "2026-12-07", "today": {"close": 100.0}},
                enhanced_context={"today": {"close": 100.0}},
                realtime_quote={"price": 100.0, "source": "tencent"},
                trend_result={"trend_status": "多头排列"},
                chip_data=None,
                fundamental_context=ctx_day2,
                news_context="",
                news_result_count=0,
                metadata={"trigger_source": "api"},
            )
        )
        self.assertNotIn("upcoming_dividends", pack_day2.blocks["fundamentals"].items)
        self.assertEqual(pack_day2.blocks["fundamentals"].warnings, [])

        # Defense-in-depth: even if a caller hands a stale Day-1 fundamental_context
        # into AnalysisContextBuilder for a Day-2 session, T+1 is suppressed.
        stale_pack = AnalysisContextBuilder.build(
            PipelineAnalysisArtifacts(
                code="600519",
                stock_name="贵州茅台",
                market="cn",
                phase={"market": "cn", "phase": "premarket", "session_date": "2026-12-07"},
                base_context={"date": "2026-12-07", "today": {"close": 100.0}},
                enhanced_context={"today": {"close": 100.0}},
                realtime_quote={"price": 100.0, "source": "tencent"},
                trend_result={"trend_status": "多头排列"},
                chip_data=None,
                fundamental_context=ctx_day1,
                news_context="",
                news_result_count=0,
                metadata={"trigger_source": "api"},
            )
        )
        self.assertNotIn("upcoming_dividends", stale_pack.blocks["fundamentals"].items)
        self.assertEqual(stale_pack.blocks["fundamentals"].warnings, [])


if __name__ == "__main__":
    unittest.main()
