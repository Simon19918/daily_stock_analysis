"""Read published SW2021 level-2 sector data without importing or starting QT."""
import logging
import math
from contextlib import closing

from dotenv import dotenv_values

from src.core.trading_calendar import get_effective_trading_date

logger = logging.getLogger(__name__)


class QtSectorReader:
    name = "qt.trade_sector_daily"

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

    def get_sector_rankings(self, n=5):
        if n <= 0:
            return [], []
        day = get_effective_trading_date("cn")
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
