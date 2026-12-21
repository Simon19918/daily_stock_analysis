"""Walk-forward factor-only experiment for the CN momentum-quality screen."""
from dataclasses import asdict, replace
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from .daily import compute_daily_features, with_relative_strength
from .filter import apply_hard_filters, without_daily_filters
from .pipeline import _sector_pool, _sort_screened_candidates
from .risk import position_weight
from .scorer import compute_screen_scores
from .strategy import load_strategy

RS = (50, 60, 70)
MOM = (0, 3, 6)
COST = 0.0015
MIN_ACTIVE = 0.60


def _prepare(snapshot, history, future, config, sizes=(24, 60)):
    filtered = apply_hard_filters(snapshot, config.hard_filters)
    ranked = _sort_screened_candidates(compute_screen_scores(filtered, config), config)
    pools = {n: _sector_pool(ranked, n, config.portfolio_profile).copy() for n in sizes}
    indicators = {}
    quotes = {}
    for symbol in set().union(*(frame.symbol for frame in pools.values())):
        hist = pd.DataFrame(list(history[symbol]), columns=['open', 'high', 'low', 'close', 'volume'])
        features = compute_daily_features(hist)
        if any(flag in str(features['daily_quality_flags']) for flag in ('invalid_ohlc', 'non_positive_price')):
            continue
        indicators[symbol] = features
        quotes[symbol] = [bars.get(symbol) for _, bars in future]
    for size, frame in pools.items():
        frame['_universe_value'] = frame.factor_value_score
        features = pd.DataFrame.from_dict(indicators, orient='index')
        pools[size] = with_relative_strength(frame.join(features, on='symbol', how='inner'))
    return pools, quotes


def _path(bars, cost):
    """Next open to rebalance open. Use pre_close for corporate-action neutral P&L."""
    first = bars[0]
    if first is None or (first[1] == first[2] and first[0] > first[5]):
        return None
    values = [first[3] / first[0] / (1 + cost)]
    for bar in bars[1:-1]:
        values.append(values[-1] * (bar[3] / bar[5] if bar else 1))
    last = bars[-1]
    if last is None or (last[1] == last[2] and last[0] < last[5]):
        raise ValueError("Cannot assume an executable exit")
    values[-1] *= last[0] / last[5] * (1 - cost)
    return np.array(values)


def _metrics(returns):
    r = np.asarray(returns)
    nav = np.r_[1., (1+r).cumprod()]
    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(252) if r.std() else 0.
    # Circular block bootstrap preserves within-holding-period dependence.
    starts = np.random.default_rng(42).integers(len(r), size=(1000, (len(r)+9)//10, 1))
    blocks = r[(starts + np.arange(10)) % len(r)].reshape(1000, -1)[:, :len(r)]
    sd = blocks.std(axis=1, ddof=1)
    boot = np.divide(blocks.mean(axis=1)*np.sqrt(252), sd, out=np.zeros(len(sd)), where=sd > 0)
    return dict(total=float(nav[-1]-1), annual=float(nav[-1]**(252/len(r))-1),
                drawdown=float(1-(nav/np.maximum.accumulate(nav)).min()), sharpe=float(sharpe),
                ci=np.quantile(boot, [.025,.975]).tolist())


def _evaluate(periods, config, size, rs=None, mom=None, *, label="", budget=None):
    blend = config.scoring_profile.get("trend_blend", 0)
    gates = replace(config.hard_filters, require_strict_ma_bullish=rs is not None,
                    change_60d_min=0.0001 if rs is not None else None,
                    relative_strength_min=rs, multi_momentum_min=mom)
    log = []
    pnl = {'base': [], 'stress': []}
    for signal, entry, exit_day, pools, quotes in periods:
        valid = apply_hard_filters(pools[size], gates)
        if blend:
            valid = valid.dropna(subset=["relative_strength", "multi_momentum", "change_60d", "strict_ma_bullish"])
        symbols = []
        weights = {}
        if not valid.empty:
            ranked = _sort_screened_candidates(compute_screen_scores(valid, config), config)
            selected = _sector_pool(ranked, 12, config.portfolio_profile).head(3)
            symbols = selected.symbol.tolist()
            for row in selected.itertuples():
                weights[row.symbol] = position_weight(row.volatility_20d_pct, budget, 3) if budget else 1/3
        filled = []
        for case, cost in [('base', COST), ('stress', COST*1.5)]:
            nav = np.ones(len(next(iter(quotes.values()))) - 1)
            filled = []
            for symbol in symbols:
                if not weights[symbol]:
                    continue
                try:
                    path = _path(quotes[symbol], cost)
                except ValueError as exc:
                    raise ValueError(f'{symbol} {exit_day}: {exc}') from exc
                if path is not None:
                    nav += (path-1) * weights[symbol]
                    filled.append(symbol)
            if case == "base":
                net = float(nav[-1]-1)
            pnl[case].extend(nav / np.r_[1., nav[:-1]] - 1)
        log.append(dict(signal=signal, entry=entry, exit=exit_day, picks=symbols, filled=filled,
                        weights=weights, exposure=sum(weights[s] for s in filled), net=net))
    active = sum(bool(row['filled']) for row in log) / len(log)
    return dict(label=label, pool=size, rs=rs, momentum=mom, blend=blend, budget=budget,
                active=active, periods=len(log), trades=log,
                exposure=float(np.mean([row["exposure"] for row in log])),
                **{k: _metrics(r) for k, r in pnl.items()})


def _select(groups):
    # Prefer consistent neighbours over an isolated training peak.
    for i, group in enumerate(groups):
        neighbours = groups[max(0, i-1):i+2]
        group['eligible'] = group['active'] >= MIN_ACTIVE
        group['robust_score'] = float(np.mean([g['stress']['sharpe'] for g in neighbours]))
    return max((g for g in groups if g['eligible']), key=lambda g: g['robust_score'])


def _fit(periods, config):
    controls = [_evaluate(periods, config, n) for n in (24, 60)]
    strength = [_evaluate(periods, config, 60, rs, 0) for rs in RS]
    rs = _select(strength)['rs']
    momentum = [_evaluate(periods, config, 60, rs, m) for m in MOM]
    return controls + strength + momentum, _select(momentum)


def _comparison_cases(experiment):
    """Fixed controls and one-variable sensitivities. No selection on validation results."""
    size = experiment.portfolio_profile["research_pool_size"]
    blend = experiment.scoring_profile["trend_blend"]
    budget = experiment.portfolio_profile["volatility_budget_pct"]
    return [
        ("v1.3", 60, True, 0, None),
        ("pool_only", size, True, 0, None),
        ("soft_only", 60, False, blend, None),
        ("sizing_only", 60, True, 0, budget),
        ("pool_no_trend_overlay", size, False, 0, None),
        ("pool_soft", size, False, blend, None),
        ("v1.4", size, False, blend, budget),
        ("pool_80", 80, False, blend, budget),
        ("blend_25", size, False, .25, budget),
        ("blend_45", size, False, .45, budget),
        ("budget_12", size, False, blend, 12),
        ("budget_18", size, False, blend, 18),
    ]


def _compare(periods, config, cases):
    groups = []
    for label, size, hard, blend, budget in cases:
        spec = replace(config, scoring_profile={**config.scoring_profile, "trend_blend": blend})
        group = _evaluate(periods, spec, size, 70 if hard else None, 0 if hard else None,
                          label=label, budget=budget)
        group["passes"] = (group["active"] >= MIN_ACTIVE and group["base"]["sharpe"] > 1
                           and group["base"]["drawdown"] <= .15 and group["stress"]["total"] > 0)
        groups.append(group)
        print(label, round(group["base"]["total"], 4), round(group["base"]["sharpe"], 3),
              round(group["base"]["drawdown"], 4), flush=True)
    return groups


def calibrate(periods, *, split, output, metadata, compare=False):
    config = load_strategy(Path(__file__).with_name('strategies') / 'momentum_quality.yaml').screening
    config = replace(config, hard_filters=without_daily_filters(config.hard_filters))
    cases = []
    if compare:
        experiment = load_strategy(Path(__file__).with_name("strategies") / "momentum_quality_experimental.yaml")
        cases = _comparison_cases(experiment.screening)
        config = replace(experiment.screening, hard_filters=without_daily_filters(experiment.screening.hard_filters))
    run_id = uuid4().hex
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f'trend-{run_id}.json'
    report = dict(run_id=run_id, market=metadata, split=split, config=asdict(config),
                  switches=dict(ai=False, live_heat=False, post_analyzers=False, risk=False,
                                sector_pool=True, shortlist=12, slots=3, cost=COST, stress=COST*1.5,
                                min_active=MIN_ACTIVE, rs_grid=RS, momentum_grid=MOM))
    if compare:
        report["switches"].update(cases=cases, comparison=True, version=experiment.version,
                                  target_sharpe=1, max_drawdown=.15, require_positive_stress=True)
        report["switches"].pop("rs_grid")
        report["switches"].pop("momentum_grid")
    sizes = sorted({case[1] for case in cases}) if compare else [24, 60]
    print('Run', run_id, flush=True)
    batch = []
    selected = None
    for signal, snapshot, history, future in periods:
        end = future[-1][0]
        if signal < split <= end:
            continue
        if signal >= split and selected is None:
            if compare:
                report["train"] = _compare(batch, config, cases)
                selected = True
            else:
                report['train'], selected = _fit(batch, config)
                report['selected'] = {k: selected[k] for k in ('pool', 'rs', 'momentum')}
                print('Locked', report['selected'], flush=True)
            destination.write_text(json.dumps(report, ensure_ascii=False), encoding='utf8')
            batch = []
        pools, quotes = _prepare(snapshot, history, future, config, sizes)
        batch.append((signal, future[0][0], end, pools, quotes))
        if len(batch) % 10 == 1:
            print(signal, len(snapshot), len(batch), flush=True)
    if not selected or not batch:
        raise ValueError('Need both training and held-out periods')
    if compare:
        report["test"] = _compare(batch, config, cases)
    else:
        report['test'] = [_evaluate(batch, config, n) for n in (24, 60)]
        report['test'].append(_evaluate(batch, config, 60, selected['rs'], selected['momentum']))
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    return destination
