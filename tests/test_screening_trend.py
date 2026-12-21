"""Regression checks for the trend-quality screening and calibration path."""

import pandas as pd
import pytest

from src.services.screening.daily import compute_daily_features, with_relative_strength
from src.services.screening.filter import (
    apply_hard_filters, hard_filter_waterfall, requires_daily_features, without_daily_filters,
)
from src.services.screening.models import HardFilterConfig


def test_full_windows_and_strict_alignment():
    hist = pd.DataFrame({"close": range(100, 161)})
    row = compute_daily_features(hist)
    assert row["strict_ma_bullish"]
    assert row["change_5d"] == pytest.approx(3.2258)
    assert row["change_20d"] == pytest.approx(14.2857)
    assert row["multi_momentum"] == pytest.approx(30.3594, abs=0.0001)
    assert not compute_daily_features(hist.assign(close=100))["strict_ma_bullish"]
    assert compute_daily_features(hist.iloc[1:])["multi_momentum"] is None


def test_rs_fixed_before_gates_and_missing_data_rejected():
    pool = pd.DataFrame(dict(change_20d=[1, 3, 3, 5, 9], multi_momentum=[6, 4, 1, 9, None],
                             strict_ma_bullish=[True, True, True, False, True]))
    ranked = with_relative_strength(pool)
    assert ranked.relative_strength.iloc[:4].tolist() == [25, 62.5, 62.5, 100]
    assert pd.isna(ranked.relative_strength.iloc[-1])
    gates = HardFilterConfig(exclude_st=False, require_strict_ma_bullish=True,
                             relative_strength_min=60, multi_momentum_min=3)
    assert requires_daily_features(gates)
    assert not requires_daily_features(without_daily_filters(gates))
    assert list(apply_hard_filters(ranked, gates).index) == [1]
    assert len(hard_filter_waterfall(ranked, gates)) == 3


def test_day_after_signal_costs_and_blocked_orders():
    from src.services.screening.trend_backtest import _path
    # Signal close 100, gap to 110, close 121. Ex-date pre-close 110, exit at 110.
    entry = (110, 121, 109, 121, 50, 100, 10)
    exit_bar = (110, 118, 109, 114, 50, 110, 10)
    assert _path([entry, exit_bar], .0015)[-1] == pytest.approx(1.1 * .9985 / 1.0015)
    assert _path([None, exit_bar], 0) is None
    assert _path([(110, 110, 110, 110, 1, 100, 10), exit_bar], 0) is None
    with pytest.raises(ValueError, match="executable exit"):
        _path([entry, None], 0)


def test_candidate_context_and_training_constraints():
    from src.services.screening.pipeline import _df_to_picks
    from src.services.screening.ranker import _candidate_detail
    from src.services.screening.trend_backtest import _metrics, _select
    pool = pd.DataFrame([dict(code="000001", name="example", change_20d=5, multi_momentum=7,
                              strict_ma_bullish=True, relative_strength=83.333)])
    pick, = _df_to_picks(pool)
    assert pick.strict_ma_bullish
    for mode in ("compact", "full"):
        prompt = _candidate_detail(pick, detail=mode)
        assert "relative_strength=83.33" in prompt and "multi_momentum=7" in prompt
    assert _metrics([-.1, .05, -.1, 0])["drawdown"] == pytest.approx(.1495)
    low = dict(active=.2, stress={"sharpe": 3})
    regular = dict(active=.9, stress={"sharpe": .8})
    assert _select([regular, low]) is regular


def test_experiment_scores_weak_trends_and_sizes_after_reranking(monkeypatch):
    from pathlib import Path
    from src.services.screening import pipeline
    from src.services.screening.config import Config
    from src.services.screening import daily

    snapshot = pd.DataFrame([
        dict(code=f"{i:06d}", name=f"Sample {i}", price=15., amount=4e8, total_mv=1e10,
             industry="Example", pe_ratio=16, pb_ratio=2, change_pct=1., volume_ratio=1.5,
             turnover_rate=3.) for i in range(1, 6)
    ])
    monkeypatch.setattr(pipeline, "fetch_snapshot_with_fallback", lambda *a, **kw: snapshot.copy())
    monkeypatch.setattr(daily, "daily_history_is_stale", lambda *a, **kw: False)
    monkeypatch.setattr(pipeline, "apply_dsa_provider_context", lambda *a: [])
    cfg = Config(strategies_dir=Path(pipeline.__file__).parent / "strategies", post_analyzers=[],
                 risk_enabled=False, portfolio_diversity_enabled=False, daily_enrich_enabled=False)

    def fetch(code, **kwargs):
        direction = {"000001": 1, "000002": .1, "000003": -.5, "000004": 0, "000005": -.3}[code]
        return pd.DataFrame({"close": [100 + direction * i for i in range(120)]})

    result = pipeline.screen("momentum_quality_experimental", config=cfg, use_llm=False, max_output=3,
                             daily_history_fetcher=fetch, explain_filters=True)
    assert result.daily_enriched and result.daily_enrich_count == 5
    assert result.after_filter_count == 5
    assert len(result.picks) == 3
    assert any(not p.strict_ma_bullish for p in result.picks)
    assert all(0 <= p.trend_score <= 100 for p in result.picks)
    assert all(0 <= p.target_weight <= 1/3 for p in result.picks)
    assert any("target exposure" in note for note in result.degradation)


def test_volatility_budget_no_leverage_or_missing_data_fallback():
    from src.services.screening.risk import position_weight
    assert position_weight(10, 15, 3) == pytest.approx(1/3)
    assert position_weight(30, 15, 3) == pytest.approx(1/6)
    assert position_weight(60, 15, 3) == pytest.approx(1/12)
    for bad in (None, 0, float("nan"), float("inf"), -1):
        assert position_weight(bad, 15, 3) == 0


def test_trend_blend_only_affects_second_stage():
    from src.services.screening.scorer import compute_screen_scores
    from src.services.screening.models import ScreeningConfig
    raw = pd.DataFrame({"change_pct": [1, 1], "price": [10, 10]})
    cfg = ScreeningConfig(factor_weights={"momentum": 1})
    before = compute_screen_scores(raw, cfg)
    cfg.scoring_profile["trend_blend"] = .35
    assert compute_screen_scores(raw, cfg).equals(before)
    daily = raw.assign(relative_strength=[20, 90], strict_ma_bullish=[False, True],
                       multi_momentum=[-10, 12], change_60d=[-5, 10])
    result = compute_screen_scores(daily, cfg)
    assert len(result) == 2 and result.trend_score.iloc[0] < result.trend_score.iloc[1]
    assert result.screen_score.iloc[0] < result.screen_score.iloc[1]


def test_backtest_dynamic_sizing_uses_signal_risk_and_preserves_cash():
    from src.services.screening.models import ScreeningConfig
    from src.services.screening.trend_backtest import _evaluate, COST

    pool = pd.DataFrame({"symbol": ["A", "B"], "name": ["first", "second"], "price": [10., 10.],
                         "change_pct": [1., 1.], "volatility_20d_pct": [30., 15.]})
    entry = (10., 11., 9., 11., 100., 10., 1000.)
    exit_bar = (11., 12., 10., 12., 100., 11., 1000.)
    quotes = {"A": [entry, exit_bar], "B": [None, exit_bar]}
    periods = [("signal", "next", "end", {2: pool}, quotes)] * 3
    cfg = ScreeningConfig(factor_weights={"momentum": 1.})
    fixed = _evaluate(periods, cfg, 2)
    scaled = _evaluate(periods, cfg, 2, budget=15)
    assert fixed["trades"][0]["picks"] == scaled["trades"][0]["picks"]
    assert scaled["trades"][0]["filled"] == ["A"]
    assert scaled["exposure"] == pytest.approx(1/6)
    assert scaled["trades"][0]["net"] == pytest.approx((1.1 * (1-COST)/(1+COST)-1)/6)
    assert scaled["stress"]["total"] < scaled["base"]["total"]
