"""Single-stock Tushare Pro inputs for the existing mainland fundamental blocks."""

import math
import time
from decimal import Decimal, InvalidOperation
from datetime import date, datetime

import pandas as pd

from .fundamental_adapter import (
    _build_dividend_payload, _earnings_quick_summary, _recent_report_dates, _safe_float,
)


def _number(value):
    value = _safe_float(value)
    return value if value is not None and math.isfinite(value) else None


def _holder_changes(holders):
    """Separate individual changes from the change in two complete top-ten totals."""
    if holders.empty or "holder_name" not in holders:
        return {}, {}
    periods = []
    for _, group in holders.groupby("end_date", sort=False):
        names = group.holder_name.fillna("").str.strip()
        if len(names) != 10 or names.isna().any() or names.eq("").any() or not names.is_unique:
            break
        periods.append(dict(zip(names, group.to_dict("records"))))
    if not periods:
        return {}, {}
    current = periods[0]
    previous = periods[1] if len(periods) == 2 else {}

    def shares(row):
        value = _number(row.get("hold_amount"))
        return int(value) if value is not None and value > 0 and value.is_integer() else None

    changes = []
    derived = 0
    for name, row in current.items():
        change = _number(row.get("hold_change"))
        if change is None and name in previous:
            now, before = shares(row), shares(previous[name])
            if now is not None and before is not None:
                change = now - before
                derived += 1
        if change is not None:
            changes.append(change)

    entrants = len(current.keys() - previous.keys()) if previous else 0
    coverage = {"known": len(changes), "derived": derived, "entrants": entrants}
    data = {}
    if len(changes) == 10:
        data["top10_holder_change"] = sum(changes)
    elif changes:
        data["known_holder_change_sum"] = sum(changes)
    if previous and entrants and len(changes) < 10:
        now = [shares(row) for row in current.values()]
        before = [shares(row) for row in previous.values()]
        if None not in now and None not in before:
            data["top10_total_shares_delta"] = sum(now) - sum(before)
            coverage["aggregate"] = True
    return data, coverage


FLOW_COLUMNS = ("buy_lg_amount", "sell_lg_amount", "buy_elg_amount", "sell_elg_amount")


def main_net_yuan(values) -> Decimal:
    """大单和特大单净买入。Tushare 的金额单位为万元。"""
    try:
        amounts = [Decimal(str(value)) for value in values]
    except InvalidOperation:
        raise ValueError("invalid moneyflow amounts") from None
    if not all(v.is_finite() and v >= 0 for v in amounts):
        raise ValueError("invalid moneyflow amounts")
    buy, sell, extra_buy, extra_sell = amounts
    net = (buy - sell + extra_buy - extra_sell) * 10000
    if not math.isfinite(float(net)):
        raise ValueError("invalid moneyflow net amount")
    return net


def get_tushare_stock_flow(fetcher, code: str) -> dict:
    """Compute main-order net amounts in yuan for consecutive completed CN sessions."""
    now = fetcher._get_china_now()
    today = now.strftime("%Y%m%d")
    dates = fetcher._get_trade_dates(today)
    sessions = sorted(
        {day for day in dates if day < today or (day == today and now.hour >= 15)},
        reverse=True,
    )[:10]
    if not sessions:
        raise ValueError("missing trading calendar")

    symbol = fetcher._convert_stock_code(code)
    columns = list(FLOW_COLUMNS)
    frame = fetcher._invoke_pro_api(
        "moneyflow", ts_code=symbol, start_date=sessions[-1], end_date=sessions[0],
        fields="ts_code,trade_date," + ",".join(columns),
    )
    if frame.empty or not {"ts_code", "trade_date", *columns}.issubset(frame.columns):
        raise ValueError("missing moneyflow fields")
    frame = frame.loc[frame.ts_code == symbol]
    amounts = []
    for day in sessions:
        rows = frame.loc[frame.trade_date == day, columns]
        if len(rows) != 1:
            break
        try:
            amounts.append(main_net_yuan(rows.iloc[0]))
        except ValueError:
            break
    if not amounts:
        raise ValueError("missing or invalid latest moneyflow")
    return {
        "trade_date": datetime.strptime(sessions[0], "%Y%m%d").date().isoformat(),
        "main_net_inflow": float(amounts[0]),
        "inflow_5d": float(sum(amounts[:5])) if len(amounts) >= 5 else None,
        "inflow_10d": float(sum(amounts)) if len(amounts) == 10 else None,
    }


def get_tushare_fundamentals(fetcher, code: str, today: date, budget: float, run) -> dict:
    """Bound each endpoint separately so a late response cannot discard earlier results."""
    ts_code = fetcher._convert_stock_code(code)
    day = today.strftime("%Y%m%d")
    periods = _recent_report_dates(datetime.combine(today, datetime.min.time()))
    deadline = time.monotonic() + budget
    chain, errors = [], []
    result = {"valuation": {}, "growth": {}, "earnings": {}, "institution": {},
              "source_chain": chain, "errors": errors, "status": "partial"}

    def query(api, fields, **params):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            errors.append(f"tushare.{api}: budget exhausted")
            return pd.DataFrame()
        frame, error, ms = run(
            lambda: fetcher._invoke_pro_api(api, ts_code=ts_code, fields="ts_code," + fields, **params),
            min(remaining, budget / 3), f"tushare.{api}", quarantine_key=("tushare", api),
        )
        entry = {"provider": f"tushare.{api}", "duration_ms": ms, "result": "failed"}
        chain.append(entry)
        if error or not isinstance(frame, pd.DataFrame):
            # Do not persist raw HTTP exceptions or gateway messages.
            from .tushare_fetcher import is_tushare_permission_message, is_tushare_rate_limit_message
            reason = "timeout" if "timeout" in str(error).lower() else "request failed"
            if is_tushare_permission_message(str(error)):
                reason = "permission denied"
            elif is_tushare_rate_limit_message(str(error)):
                reason = "rate limited"
            errors.append(f"tushare.{api}: {reason}")
            return pd.DataFrame()
        if frame.empty:
            entry["result"] = "empty"
            return pd.DataFrame()
        if "ts_code" not in frame:
            errors.append(f"tushare.{api}: missing stock code")
            return pd.DataFrame()
        frame = frame.loc[frame.ts_code == ts_code].copy()
        entry["result"] = "ok" if not frame.empty else "empty"
        return frame

    def reports(api, fields, **params):
        df = query(api, "ann_date,end_date," + fields, start_date=periods[-1], end_date=day, **params)
        if df.empty or not {"ann_date", "end_date"} <= set(df):
            return pd.DataFrame()
        valid = df.end_date.isin(periods) & pd.to_datetime(
            df.ann_date, format="%Y%m%d", errors="coerce"
        ).notna()
        valid &= df.ann_date.astype(str) <= day
        if "f_ann_date" in df:
            valid &= df.f_ann_date.isna() | (df.f_ann_date.astype(str) <= day)
        if "report_type" in params:
            if "report_type" not in df:
                return pd.DataFrame()
            valid &= df.report_type.astype(str) == params["report_type"]
        return df.loc[valid].sort_values(["end_date", "ann_date"], ascending=False)

    basic = query("daily_basic", "trade_date,pe_ttm,pb,total_mv,circ_mv", trade_date=day)
    if "trade_date" in basic:
        for row in basic.loc[basic.trade_date == day].head(1).to_dict("records"):
            for key, column in (("pe_ratio", "pe_ttm"), ("pb_ratio", "pb"),
                                ("total_mv", "total_mv"), ("circ_mv", "circ_mv")):
                value = _number(row.get(column))
                if value is not None:
                    result["valuation"][key] = value * 10000 if key.endswith("_mv") else value

    result["valuation_chain"] = chain[:]
    result["valuation_errors"] = errors[:]
    chain.clear()
    errors.clear()
    indicators = reports("fina_indicator", "or_yoy,netprofit_yoy,roe,grossprofit_margin")
    income = reports("income", "report_type,f_ann_date,revenue,n_income_attr_p", report_type="1")
    cash = reports("cashflow", "report_type,f_ann_date,n_cashflow_act", report_type="1")
    earnings = result["earnings"]
    period = max((df.iloc[0].end_date for df in (indicators, income, cash) if not df.empty), default=None)
    if period:
        def latest(df):
            return df.iloc[0] if not df.empty and df.iloc[0].end_date == period else {}

        metrics, profit, flow = latest(indicators), latest(income), latest(cash)
        growth = {key: _number(metrics.get(field)) for key, field in (
            ("revenue_yoy", "or_yoy"), ("net_profit_yoy", "netprofit_yoy"),
            ("roe", "roe"), ("gross_margin", "grossprofit_margin"),
        )}
        result["growth"] = {k: v for k, v in growth.items() if v is not None}
        report = {"revenue": _number(profit.get("revenue")),
                  "net_profit_parent": _number(profit.get("n_income_attr_p")),
                  "operating_cash_flow": _number(flow.get("n_cashflow_act")), "roe": growth["roe"]}
        if any(v is not None for v in report.values()):
            report["report_date"] = datetime.strptime(period, "%Y%m%d").date().isoformat()
            earnings["financial_report"] = report

    if period and any(not df.empty and df.iloc[0].end_date != period for df in (indicators, income, cash)):
        errors.append("tushare: inconsistent report periods")
    dividends = query("dividend", "div_proc,imp_ann_date,record_date,ex_date,cash_div_tax")
    if {"div_proc", "imp_ann_date", "ex_date", "cash_div_tax"} <= set(dividends):
        implemented = dividends.loc[
            (dividends.div_proc == "实施") & (dividends.imp_ann_date.astype(str) <= day)
            & dividends.ex_date.notna()
        ].rename(columns={"cash_div_tax": "每股分红", "imp_ann_date": "实施公告日",
                          "ex_date": "除权除息日", "record_date": "股权登记日"})
        dividend = _build_dividend_payload(implemented, code, reference_date=today)
        if dividend:
            earnings["dividend"] = dividend

    holders = reports("top10_holders", "holder_name,hold_amount,hold_change")
    result["institution"], result["holder_coverage"] = _holder_changes(holders)

    forecast = reports("forecast", "type,summary")
    if not forecast.empty:
        for key in ("summary", "type"):
            value = forecast.iloc[0].get(key)
            if isinstance(value, str) and value.strip():
                earnings["forecast_summary"] = value.strip()[:200]
                break
    quick = reports("express", "revenue,n_income")
    if not quick.empty:
        summary = _earnings_quick_summary(quick.iloc[0].rename(
            {"revenue": "营业收入-营业收入", "n_income": "净利润-净利润"}))
        if summary:
            earnings["quick_report_summary"] = summary
    return result
