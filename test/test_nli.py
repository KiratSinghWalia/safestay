from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.nli import to_probs


def test_probs_sum_to_one_and_use_model_label_names():
    p = to_probs([2.0, 0.0, -1.0], {0: "ENTAILMENT", 1: "Neutral", 2: "contradiction"})
    assert set(p) == {"entailment", "neutral", "contradiction"}
    assert abs(sum(p.values()) - 1) < 0.01
    assert max(p, key=p.get) == "entailment"


def test_label_order_comes_from_the_model_not_from_us():
    p = to_probs([2.0, 0.0, -1.0], {0: "contradiction", 1: "neutral", 2: "entailment"})
    assert max(p, key=p.get) == "contradiction"

