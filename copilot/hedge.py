"""Hedge guard: a memo must not cite a rule while doubting that it applies.

Doubt belongs in open_questions, not in a cited rule's "why".
Used by memo_agent next to the grounding checks: any problem -> retry with feedback.
"""
from __future__ import annotations

import re

# AI-drafted: phrases that mean "this rule may not apply". You own this list.
# Kept narrow on purpose: every hit triggers a paid retry.
HEDGE = re.compile(
    r"\b("
    r"may not|might not|may or may not|possibly not|"
    r"does not (?:directly |clearly |fully )?apply|"
    r"not (?:directly|clearly|fully) appl\w*|"
    r"unclear (?:whether|if)|uncertain|a stretch"
    r")\b",
    re.IGNORECASE,
)


def _as_dict(memo) -> dict:
    return memo.model_dump() if hasattr(memo, "model_dump") else dict(memo)


def hedge_problems(memo) -> list[str]:
    """Return one feedback line per cited rule whose 'why' hedges. Empty list = OK."""
    problems = []
    for rule in _as_dict(memo).get("rules", []) or []:
        rule = _as_dict(rule)
        rule_id = rule.get("rule_id") or rule.get("id") or rule.get("rule") or "?"
        why = rule.get("why", "") or ""
        hit = HEDGE.search(why)
        if hit:
            problems.append(
                f"hedged citation: rule {rule_id} is cited but its 'why' says "
                f"'{hit.group(0)}'. Either the rule applies (state why, without doubt) "
                f"or remove it from rules and put the doubt in open_questions."
            )
    return problems
