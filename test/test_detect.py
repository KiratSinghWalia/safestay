"""Tests for detect/policy.py: zone logic and cost arithmetic on a tiny hand-made table."""
import pandas as pd
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
COSTS = {"missed_scam": 100, "wrong_block": 10, "review": 1}
DF = pd.DataFrame({
    "scam_score": [0.1, 0.2, 0.5, 0.6, 0.9, 0.95],
    "is_scam":    [False, True, False, True, False, True],
})
from detect.policy import NO_BLOCK, at_real_rate, policy_cost

def test_zones_and_cost():
    r = policy_cost(DF, low=0.3, high=0.8, costs=COSTS)
    # allow: 0.1 (legit), 0.2 (scam -> missed) | review: 0.5, 0.6 | block: 0.9 (legit -> wrong), 0.95
    assert (r["allowed"], r["reviewed"], r["blocked"]) == (2, 2, 2)
    assert (r["missed_scams"], r["wrong_blocks"]) == (1, 1)
    assert r["total_cost"] == 1 * 100 + 1 * 10 + 2 * 1


def test_no_block_means_nothing_blocked():
    r = policy_cost(DF, low=0.0, high=NO_BLOCK, costs=COSTS)
    assert r["blocked"] == 0 and r["reviewed"] == len(DF)


def test_real_rate_counts_add_up():
    r = at_real_rate(DF, low=0.3, high=NO_BLOCK, fraud_rate=0.01, n=10_000)
    assert r["scams"] == 100
    assert r["reviewed"] + r["auto_allowed"] == 10_000