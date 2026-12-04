import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ptd.data.inject import THEFT_TYPES, InjectConfig, apply_party, apply_theft, apply_vacation, build_synthetic  # noqa: E402
from ptd.data.sgcc import CleanConfig, gap_lengths, interpolate_short_gaps, split_customers  # noqa: E402


@pytest.mark.parametrize("kind", THEFT_TYPES)
def test_theft_only_lowers_inside_window(kind):
    rng = np.random.default_rng(0)
    x = rng.uniform(5, 15, 364)
    y, info = apply_theft(x, kind, rng, InjectConfig())
    s, e = info["theft_start"], info["theft_end"]
    assert e - s >= int(364 * 0.25)
    np.testing.assert_array_equal(y[:s], x[:s])
    np.testing.assert_array_equal(y[e:], x[e:])
    assert y[s:e].sum() < x[s:e].sum()
    assert (y >= 0).all()


def test_benign_events_direction():
    rng = np.random.default_rng(1)
    x = np.full(364, 10.0)
    party, ev = apply_party(x, rng)
    assert party.sum() > x.sum() and ev[0][0] == "party"
    vac, ev = apply_vacation(x, rng)
    assert vac.sum() < x.sum() and ev[0][0] == "vacation"


def test_build_synthetic_labels():
    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.uniform(1, 10, (500, 70)))
    series, meta = build_synthetic(df, InjectConfig(seed=3))
    assert series.shape == df.shape
    assert 0.2 < meta.label.mean() < 0.4
    assert (meta.loc[meta.label == 0, "theft_type"] == "none").all()
    assert set(meta.loc[meta.label == 1, "theft_type"]) <= set(THEFT_TYPES)
    # same seed, same result
    s2, m2 = build_synthetic(df, InjectConfig(seed=3))
    pd.testing.assert_frame_equal(series, s2)


def test_gap_lengths_and_interpolation():
    a = np.array([[1, np.nan, 3, np.nan, np.nan, np.nan, np.nan, 8]], dtype=float)
    g = gap_lengths(np.isnan(a))
    assert g.tolist() == [[0, 1, 0, 4, 4, 4, 4, 0]]
    out = interpolate_short_gaps(pd.DataFrame(a), max_gap=3).to_numpy()
    assert out[0, 1] == 2.0  # short gap filled
    assert np.isnan(out[0, 3:7]).all()  # long gap kept missing


def test_split_is_customer_disjoint_and_stratified():
    y = pd.Series([1] * 100 + [0] * 900, index=[f"c{i}" for i in range(1000)])
    split = split_customers(y, CleanConfig())
    assert split.index.is_unique
    rates = y.groupby(split).mean()
    assert np.allclose(rates, 0.1, atol=0.01)


def test_features_and_metrics():
    from ptd.features import FEATURE_TEXT, extract_features
    from ptd.metrics import evaluate, map_at_k

    rng = np.random.default_rng(4)
    dates = pd.date_range("2015-11-02", periods=364)
    X = rng.uniform(5, 10, (20, 364))
    X[0, 200:] *= 0.3  # sustained drop
    F = extract_features(X, dates, np.ones(364), np.zeros(364, bool))
    assert set(F.columns) <= set(FEATURE_TEXT)
    assert np.isfinite(F.to_numpy()).all()
    assert F.max_sustained_drop.idxmax() == 0
    y = np.array([1, 0, 0, 1])
    assert map_at_k(y, np.array([0.9, 0.1, 0.2, 0.8]), 2) == 1.0
    r = evaluate(y, np.array([0.9, 0.1, 0.2, 0.8]), 0.5)
    assert r["precision"] == 1.0 and r["recall"] == 1.0


def test_sentences_read_well():
    from ptd.explain import risk_level, sentence

    row = pd.Series({"drop_duration_share": 0.5})
    assert "6 months" in sentence("max_sustained_drop", 0.6, 0.05, row)
    assert "swung up" in sentence("peer_ratio_drop", -0.4, 0.0, row)
    assert sentence("unknown_feature", 1.0, 2.0, row).startswith("Unknown_feature")
    assert risk_level(0.9, 0.5, 0.6) == "High" and risk_level(0.55, 0.5, 0.6) == "Medium" and risk_level(0.1, 0.5, 0.6) == "Low"


def test_energy_balance_hook_vs_party():
    from ptd.balance import detect, segment_loss

    rng = np.random.default_rng(9)
    days = pd.date_range("2025-11-03", periods=200)
    houses = pd.DataFrame(rng.uniform(5, 10, (20, 200)), index=[f"h{i}" for i in range(20)], columns=days)
    seg = pd.Series(["A"] * 10 + ["B"] * 10, index=houses.index)
    houses.loc["h3", days[100:103]] *= 3  # party on segment A: metered
    true = houses.groupby(seg.to_numpy()).sum()
    feeder = true * (1.05 + rng.normal(0, 0.003, true.shape))
    feeder.loc["B", days[120:170]] += true.loc["B"].mean() * 0.2  # hidden hook on B
    loss = segment_loss(feeder, houses, seg)
    _, state, events = detect(loss)
    kinds = {(e["segment_id"], e["kind"]) for e in events}
    assert ("B", "sustained_leak") in kinds
    assert not any(e["segment_id"] == "A" for e in events)
    assert state.loc["B", days[130]] == 2


def test_bill_rules():
    from ptd.billing import compute_bill

    b = compute_bill(120, 2, "2026-06", 150)
    assert round(b.fixed, 2) == 300 and round(b.energy, 2) == 696 and b.payable == 0 and b.status == "fully_covered"
    assert compute_bill(170, 2, "2026-06", 150).status == "partly_covered"
    assert compute_bill(250, 2, "2026-06", 150).payable == compute_bill(250, 2, "2026-06", 150).gross
    assert compute_bill(120, 2, "2026-04", 150).true_up == 0  # true-up starts May 2026
