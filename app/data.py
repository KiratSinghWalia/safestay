"""Data loading for the SafeStay demo. Reads only saved files (cache + reports): fast, free, no LLM calls."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

MARK = {"supported": "✅", "contradicted": "❌", "unsupported": "❓"}


def read_jsonl(rel: str) -> list[dict]:
    p = ROOT / rel
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def read_json(rel: str) -> dict:
    p = ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def read_text(rel: str) -> str:
    p = ROOT / rel
    return p.read_text(encoding="utf-8") if p.exists() else ""


def rule_id(x) -> str:
    return x if isinstance(x, str) else (x.get("rule_id") or x.get("id") or "?")


def load_rules() -> dict[str, dict]:
    p = ROOT / "policy" / "rules.yml"
    if not p.exists():
        return {}
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    rules = data.get("rules", data) if isinstance(data, dict) else data
    return {r["id"]: r for r in rules}


def load_cases() -> dict[str, dict]:
    """message_id -> memo row + its verification verdicts + human labels (for the 'show labels' toggle)."""
    memos = {m["message_id"]: m for m in read_jsonl("reports/ch3_memos.jsonl")}
    ver = {v["message_id"]: v for v in read_jsonl("reports/ch3_verification.jsonl")}
    labels = {(l["message_id"], l["claim_id"]): l for l in read_jsonl("data/claim_labels.jsonl")}
    for mid, m in memos.items():
        verdicts = ver.get(mid, {}).get("verdicts", [])
        for c in verdicts:
            lab = labels.get((mid, c["claim_id"]))
            c["human_label"] = (lab["is_true"] if lab and lab.get("text") == c.get("text") else None)
            c["display"] = display_mark(c)
        m["verdicts"] = verdicts
    return memos


def display_mark(c: dict) -> tuple[str, str]:
    """(icon, note). Summary sentences the checker could not confirm are shown grey as 'not verified',
    because most summary 'unsupported' verdicts were false alarms in Chapter 3/4."""
    v = c.get("verdict", "")
    if v == "unsupported" and str(c.get("source", "")).startswith("summary"):
        return "⚪", "not verified"
    return MARK.get(v, "•"), v


def conversation(m: dict) -> list[dict]:
    case = m.get("case") or {}
    return case.get("messages") or case.get("history") or []


def test_rows() -> dict[str, dict]:
    return {r["message_id"]: r for r in read_jsonl("data/final/test.jsonl")}
