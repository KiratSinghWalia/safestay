from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from copilot.hedge import hedge_problems


def memo(*whys, questions=()):
    return {"rules": [{"rule_id": f"R-{i}", "why": w} for i, w in enumerate(whys)],
            "open_questions": list(questions)}


def test_clean_memo_passes():
    assert hedge_problems(memo("The host asks for payment by UPI outside the app.")) == []


def test_hedge_in_rule_why_is_caught():
    probs = hedge_problems(memo("Fine.", "The guest asks for Instagram, but this may not apply at inquiry."))
    assert len(probs) == 1 and "R-1" in probs[0] and "may not" in probs[0]


def test_doubt_in_open_questions_is_allowed():
    assert hedge_problems(memo("Clear.", questions=["It may not be the real host?"])) == []


def test_no_rules_is_ok():
    assert hedge_problems({"rules": []}) == []
    assert hedge_problems({}) == []


def test_pydantic_memo_works():
    from pydantic import BaseModel

    class Rule(BaseModel):
        rule_id: str
        why: str

    class Memo(BaseModel):
        rules: list[Rule]

    m = Memo(rules=[Rule(rule_id="PHISH-02", why="Payment failed is a stretch here.")])
    assert "PHISH-02" in hedge_problems(m)[0]
