
import re

from copilot.schema import Memo


def _norm(s: str) -> str:
    """lowercase + squash whitespace, so a line break or double space doesn't fail a real quote."""
    return re.sub(r"\s+", " ", s).strip().lower()


def check_against_case(memo: Memo, case: dict) -> list[str]:
    problems = []
    texts = {m["message_id"]: _norm(m["text"]) for m in case["messages"]}
    allowed_rules = set(case["retrieved_rules"])

    if memo.case_id != case["case_id"]:
        problems.append(f"case_id {memo.case_id!r} is not this case ({case['case_id']!r})")

    for i, e in enumerate(memo.evidence):
        if e.message_id not in texts:
            problems.append(f"evidence[{i}]: message {e.message_id!r} is not in this case")
        elif _norm(e.quote) not in texts[e.message_id]:
            problems.append(f"evidence[{i}]: quote {e.quote!r} is not in message {e.message_id!r}")

    for i, r in enumerate(memo.rules):
        if r.rule_id not in allowed_rules:
            problems.append(f"rules[{i}]: {r.rule_id} was not among the retrieved rules {sorted(allowed_rules)}")
        for mid in r.message_ids:
            if mid not in texts:
                problems.append(f"rules[{i}]: message {mid!r} is not in this case")

    return problems