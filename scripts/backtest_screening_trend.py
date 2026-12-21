"""Historical market adapter for BacktestService's momentum-quality calibration."""
import argparse
from collections import defaultdict, deque
from datetime import date
import json
from pathlib import Path
import sys

from dotenv import dotenv_values
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.services.backtest_service import BacktestService


def snapshot(cursor, version, day, bars):
    # Only use the name/risk and industry effective on the signal date.
    cursor.execute("""
        SELECT b.ts_code,b.total_mv,b.pe,b.pb,b.turnover_rate,b.volume_ratio,
               h.detail->>'$.risk.name',h.detail->>'$.industry.l1_name'
        FROM trade_stock_daily_basic b JOIN trade_history_coverage h
          ON h.version_id=%s AND h.trade_date=b.trade_date AND h.object_type='stock'
         AND h.object_code=b.ts_code
        WHERE b.trade_date=%s AND h.detail->>'$.risk.name_pass'='true'
    """, (version, day))
    rows = []
    for symbol, mv, pe, pb, turnover, ratio, name, sector in cursor:
        bar = bars.get(symbol)
        if bar is None or not sector or sector == 'null' or not name or name == 'null':
            continue
        _, _, _, close, _, prev, amount = bar
        rows.append((symbol, symbol[:6], name, sector, close, (close/prev-1)*100, amount*1000,
                     mv, pe, pb, turnover, ratio))
    if not rows:
        raise ValueError(f"No matched daily basics and classifications for {day}")
    frame = pd.DataFrame.from_records(rows, coerce_float=True, columns=[
        'symbol', 'code', 'name', 'industry', 'price', 'change_pct', 'amount',
        'total_mv', 'pe_ratio', 'pb_ratio', 'turnover_rate', 'volume_ratio',
    ])
    frame['total_mv'] *= 10000
    return frame


def market_periods(cursor, version, start, end, step):
    cursor.execute("""
        SELECT scope_key FROM trade_history_partition
        WHERE version_id=%s AND source_name='daily' AND scope_key<=%s ORDER BY scope_key
    """, (version, end))
    days = [row[0] for row in cursor]
    first = next(i for i, day in enumerate(days) if day >= start)
    if first < 120 or days[-1] != end:
        raise ValueError('Incomplete warmup or missing final session')
    history = defaultdict(lambda: deque(maxlen=120))
    quotes = deque(maxlen=step+2)
    for i, day in enumerate(days[first-120:], start=-120):
        cursor.execute("""
            SELECT source_rows FROM trade_history_partition
            WHERE version_id=%s AND source_name='daily' AND scope_key=%s
        """, (version, day))
        bars = {}
        for row in json.loads(cursor.fetchone()[0]):
            symbol = row['ts_code']
            bar = tuple(float(row[k]) for k in ('open','high','low','close','vol','pre_close','amount'))
            if min(bar) <= 0 or symbol in bars:
                raise ValueError(f'Invalid quote for {symbol} on {day}')
            bars[symbol] = bar
        quotes.append((day, bars))
        # Deliver forward prices separately. Do not advance the factor window past the signal.
        if len(quotes) < step + 2:
            continue
        signal, current = quotes[0]
        for symbol, bar in current.items():
            history[symbol].append(bar[:5])
        if i >= step + 1 and (i - step - 1) % step == 0:
            yield signal, snapshot(cursor, version, signal, current), history, list(quotes)[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--market-env', required=True, type=Path)
    parser.add_argument('--start', required=True, type=date.fromisoformat)
    parser.add_argument('--split', required=True, type=date.fromisoformat)
    parser.add_argument('--end', required=True, type=date.fromisoformat)
    parser.add_argument('--output', type=Path, default=Path('reports'))
    parser.add_argument('--compare', action='store_true', help='Compare fixed pool, trend and exposure changes')
    args = parser.parse_args()
    if not args.start < args.split < args.end:
        parser.error('Expected start < split < end')
    import pymysql
    env = dotenv_values(args.market_env)
    with pymysql.connect(host=env['WUCAI_SQL_HOST'], port=int(env['WUCAI_SQL_PORT']),
                         user=env['WUCAI_SQL_USERNAME'], password=env['WUCAI_SQL_PASSWORD'],
                         database=env['WUCAI_SQL_DB']) as conn, conn.cursor() as cursor:
        cursor.execute('START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY')
        cursor.execute('SELECT version_id FROM trade_history_publication')
        (version,), = cursor.fetchall()
        start, split, end = map(str, (args.start, args.split, args.end))
        print('Market version', version, start, split, end, flush=True)
        report = BacktestService.run_trend_calibration(
            market_periods(cursor, version, start, end, 10), split=split, output=args.output, compare=args.compare,
            metadata=dict(version=version, start=start, end=end, sessions=10,
                          source='daily + trade_stock_daily_basic + trade_history_coverage'),
        )
        print(report)


if __name__ == '__main__':
    main()
