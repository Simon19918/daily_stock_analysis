"""Read published SW2021 level-2 sector data without importing or starting QT."""
import logging
import math
from contextlib import closing
from copy import deepcopy
from datetime import date
from decimal import Decimal
from threading import Lock
from time import monotonic

from dotenv import dotenv_values

from src.core.trading_calendar import get_effective_trading_date

logger = logging.getLogger(__name__)


class QtSectorReader:
    name = "qt.trade_sector_daily"
    flow_source = "tushare.moneyflow+qt.sw2021.l2"
    # 大盘复盘与并行个股分析会使用不同的 reader。只共享最近一次成功的全市场汇总。
    _flow_lock = Lock()
    _flow_cache = None

    def __init__(self, env_file: str, tushare=None):
        self.env_file = env_file
        self._tushare = tushare

    def _read(self, sql, params):
        import pymysql

        cfg = dotenv_values(self.env_file, interpolate=False)
        with closing(pymysql.connect(
            host=cfg["WUCAI_SQL_HOST"], port=int(cfg["WUCAI_SQL_PORT"]),
            user=cfg["WUCAI_SQL_USERNAME"], password=cfg["WUCAI_SQL_PASSWORD"],
            database=cfg["WUCAI_SQL_DB"], charset="utf8mb4",
            connect_timeout=1, read_timeout=2, write_timeout=1,
        )) as conn:
            try:
                with conn.cursor() as cursor:
                    cursor.execute("START TRANSACTION READ ONLY")
                    cursor.execute(sql, params)
                    return cursor.fetchall()
            finally:
                conn.rollback()

    def get_sector_rankings(self, n=5, *, day=None):
        if n <= 0:
            return [], []
        day = day or get_effective_trading_date("cn")
        try:
            rows = self._read("""
                SELECT c.industry_name, s.change_pct, s.kline_stock_count,
                       m.observed, m.confirmed, m.candidates
                FROM (
                    SELECT a.l2_code, COUNT(d.stock_code) AS observed,
                           COUNT(DISTINCT CASE WHEN d.confirmed THEN d.stock_code END) AS confirmed,
                           GROUP_CONCAT(DISTINCT CASE WHEN d.pending THEN d.stock_code END) AS candidates
                    FROM trade_sw_index_member a
                    LEFT JOIN (
                        SELECT stock_code,
                               COUNT(*)=1 AND MAX(is_final=1 AND close_price IS NOT NULL) AS confirmed,
                               COUNT(*)=1 AND MAX(is_final=0 AND volume=0 AND amount=0
                                   AND close_price>0 AND open_price=close_price
                                   AND high_price=close_price AND low_price=close_price) AS pending
                        FROM trade_stock_daily WHERE trade_date=%s GROUP BY stock_code
                    ) d ON d.stock_code=a.ts_code
                    WHERE a.src='SW2021' AND a.is_active=1
                    GROUP BY a.l2_code
                ) m
                JOIN trade_sw_index_classify c ON c.index_code=m.l2_code AND c.level='L2'
                    AND c.src='SW2021' AND c.is_active=1
                LEFT JOIN trade_sector_daily s ON s.sector_name=c.industry_name
                    AND s.sector_level=2 AND s.trade_date=%s
            """, (day, day))
        except Exception as exc:
            # Driver errors may contain connection details.
            raise RuntimeError(f"QT sector read failed ({type(exc).__name__})") from None
        if not rows or len({row[0] for row in rows}) != len(rows):
            raise ValueError("QT sector coverage missing or ambiguous")
        ranked = []
        candidates = set()
        for name, change, count, observed, confirmed, codes in rows:
            pending = set(codes.split(",")) if codes else set()
            if (not name or not count or count != observed or count != confirmed + len(pending)
                    or change is None or not math.isfinite(float(change))):
                raise ValueError(f"QT incomplete sector or unconfirmed daily bars for {day}")
            candidates.update(pending)
            ranked.append({"name": name, "change_pct": float(change)})
        if candidates:
            try:
                suspended = self._tushare.get_full_day_suspensions(day) if self._tushare else set()
            except Exception as exc:
                raise RuntimeError(f"QT suspension verification failed ({type(exc).__name__})") from None
            if not candidates.issubset(suspended):
                raise ValueError(f"QT unverified suspension for {day}")
        ranked.sort(key=lambda row: (-row["change_pct"], row["name"]))
        return ranked[:n], list(reversed(ranked[-n:]))

    def get_sector_capital_flow(self, trade_date: str):
        """按已收盘交易日的个股资金流汇总当前申万二级行业，供当次复盘及个股分析使用。"""
        day = date.fromisoformat(trade_date)
        scope = getattr(self._tushare, "_token_scope", None)
        key = self.env_file, scope, day
        with self._flow_lock:
            cached = self._flow_cache
            if scope and cached and cached[0] == key and monotonic() < cached[1]:
                return deepcopy(cached[2])
            result = self._aggregate_flow(day)
            if scope:
                QtSectorReader._flow_cache = (key, monotonic() + 600, deepcopy(result))
            return result

    def _aggregate_flow(self, day: date):
        from .tushare_fundamental_adapter import FLOW_COLUMNS, main_net_yuan

        try:
            members = self._read("""
                SELECT m.ts_code, c.index_code, c.industry_name
                FROM trade_sw_index_member m JOIN trade_sw_index_classify c
                  ON c.index_code=m.l2_code AND c.src=m.src AND c.is_active=1 AND c.level='L2'
                WHERE m.src='SW2021' AND m.is_active=1
            """, ())
        except Exception as exc:
            raise RuntimeError(f"QT sector membership read failed ({type(exc).__name__})") from None
        mapping, names = {}, {}
        for symbol, code, name in members:
            if not (symbol and code and name) or symbol in mapping or names.setdefault(code, name) != name:
                raise ValueError("ambiguous SW2021 membership")
            mapping[symbol] = name
        if not mapping or len(set(names.values())) != len(names):
            raise ValueError("missing or ambiguous SW2021 industries")

        key = day.strftime("%Y%m%d")
        universe = self._tushare.get_traded_symbols(key)
        columns = ["ts_code", "trade_date", *FLOW_COLUMNS]
        frame = self._tushare._invoke_pro_api("moneyflow", trade_date=key, fields=",".join(columns))
        if (frame is None or frame.empty or not set(columns).issubset(frame.columns)
                or not frame.trade_date.astype(str).eq(key).all() or not frame.ts_code.is_unique
                or frame.ts_code.isna().any() or not universe.issubset(frame.ts_code)):
            raise ValueError("incomplete, duplicate or misdated Tushare moneyflow")
        totals = {}
        missing = []
        unclassified = Decimal(0)
        for symbol, _, *values in frame[columns].itertuples(index=False, name=None):
            # moneyflow 可能额外返回未交易股票的零额记录，以同日 daily 确定实际交易范围。
            net = main_net_yuan(values)
            if symbol not in universe:
                if net:
                    raise ValueError("moneyflow outside dated daily universe")
                continue
            name = mapping.get(symbol)
            if name is None:
                missing.append(symbol)
                unclassified += net
            else:
                totals[name] = totals.get(name, 0) + net
        if not totals:
            raise ValueError("no matching SW2021 industries")
        if missing:
            logger.warning("SW2021 L2 flow trade_date=%s unclassified=%d/%d net_cny=%s",
                           key, len(missing), len(universe), unclassified)

        def ranking(direction):
            rows = [(name, value) for name, value in totals.items() if value * direction > 0]
            rows.sort(key=lambda row: (-direction * row[1], row[0]))
            return [{"name": name, "net_inflow": float(value)} for name, value in rows[:5]]

        return dict(trade_date=day.isoformat(), source=self.flow_source, unit="CNY",
                    traded_count=len(universe), stock_count=len(universe) - len(missing),
                    industry_count=len(totals), unclassified_count=len(missing),
                    unclassified_net_inflow=float(unclassified), unclassified_codes=sorted(missing),
                    top=ranking(1), bottom=ranking(-1))

    def industry(self, symbol):
        if len(symbol) != 6 or not symbol.isdigit():
            return None
        try:
            rows = self._read("""
                SELECT c.index_code, c.industry_name
                FROM trade_sw_index_member m JOIN trade_sw_index_classify c
                  ON c.index_code=m.l2_code AND c.src=m.src AND c.is_active=1 AND c.level='L2'
                WHERE m.src='SW2021' AND m.is_active=1 AND m.ts_code IN (%s,%s,%s)
            """, (symbol + ".SH", symbol + ".SZ", symbol + ".BJ"))
            if len(rows) == 1 and all(rows[0]):
                return {"code": rows[0][0], "name": rows[0][1]}
        except Exception as exc:
            logger.warning("QT industry unavailable (%s)", type(exc).__name__)
        return None
