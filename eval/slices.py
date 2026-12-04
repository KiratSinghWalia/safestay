
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 0.40


def read(p: str) -> list[dict]:
    return [json.loads(l) for l in open(ROOT / p, encoding="utf-8") if l.strip()]


def stage(s: str | None) -> str:
    return "pre (inquiry)" if s == "inquiry" else "post (confirmed/cancelled)"


def frac(k: int, n: int) -> str:
    return f"{k}/{n} ({k / n:.0%})" if n else "-"


def detector_slices(test: list[dict]) -> dict:
    from detect.detector import Detector
    det = Detector.load()
    cells = defaultdict(lambda: {"scams": 0, "caught": 0, "legit": 0, "false_flags": 0})
    for r in test:
        flagged = det.predict(r["text"], r["sender_role"], r["booking_status"])["scam_score"] >= det.allow_below
        keys = [("all", "all"), ("language", r.get("language")), ("stage", stage(r.get("booking_status")))]
        if r["primary_label"] == "legit":
            keys.append(("legit type", "hard negative" if r.get("hard_negative") else "ordinary"))
        else:
            keys.append(("evidence", "disguised" if r.get("obfuscated") else "plain"))
        for k in keys:
            c = cells[k]
            if r["primary_label"] == "legit":
                c["legit"] += 1; c["false_flags"] += flagged
            else:
                c["scams"] += 1; c["caught"] += flagged
    return {f"{a}={b}": {"scams caught": frac(c["caught"], c["scams"]),
                         "legit wrongly flagged": frac(c["false_flags"], c["legit"])}
            for (a, b), c in sorted(cells.items())}


def retrieval_slices(rows: list[dict]) -> dict:
    from copilot.retrieve import RuleRetriever
    from detect.detector import Detector
    det, ret = Detector.load(), RuleRetriever()
    cells = defaultdict(lambda: [0, 0])
    for r in rows:
        if not r["expected_rules"]:
            continue                      # no-rule rows are not retrieval targets
        d = det.predict(r["text"], r["sender_role"], r["booking_status"])
        shown = {h["rule_id"] for h in ret.search(r["text"], d["label"], d.get("evidence"))}
        hit = any(e in shown for e in r["expected_rules"])
        for k in [("all", "all"), ("language", r.get("language")), ("stage", stage(r.get("booking_status")))]:
            cells[k][0] += hit; cells[k][1] += 1
    return {f"{a}={b}": {"right rule shown": frac(h, n)} for (a, b), (h, n) in sorted(cells.items())}


def memo_slices(test: list[dict]) -> dict:
    stage_of = {r["message_id"]: stage(r.get("booking_status")) for r in test}
    labels = {(l["message_id"], l["claim_id"]): l for l in read("data/claim_labels.jsonl")}
    keyfile = {k["message_id"]: k for k in read("data/memo_rule_labels.jsonl")}
    memos = {m["message_id"]: m for m in read("reports/ch3_memos.jsonl")}
    cells = defaultdict(lambda: {"claims": 0, "wrong": 0, "wrong_unmarked": 0, "expected": 0, "missed": 0})
    for v in read("reports/ch3_verification.jsonl"):
        mid = v["message_id"]
        keys = [("all", "all"), ("language", v.get("language")), ("stage", stage_of.get(mid))]
        for c in v["verdicts"]:
            lab = labels.get((mid, c["claim_id"]))
            if not lab or lab["text"] != c["text"]:
                continue
            for k in keys:
                cells[k]["claims"] += 1
                if not lab["is_true"]:
                    cells[k]["wrong"] += 1
                    cells[k]["wrong_unmarked"] += c["verdict"] == "supported"
        if mid in keyfile and mid in memos:
            cited = {x if isinstance(x, str) else x.get("rule_id") for x in memos[mid]["memo_rules"]}
            exp = keyfile[mid]["expected_rules"]
            for k in keys:
                cells[k]["expected"] += len(exp)
                cells[k]["missed"] += sum(e not in cited for e in exp)
    return {f"{a}={b}": {"wrong sentences": frac(c["wrong"], c["claims"]),
                         "wrong and shown as supported": frac(c["wrong_unmarked"], c["claims"]),
                         "expected rules missed": frac(c["missed"], c["expected"])}
            for (a, b), c in sorted(cells.items())}


def to_md(title: str, table: dict) -> str:
    cols = list(next(iter(table.values())))
    out = [f"### {title}", "", "| slice | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    out += [f"| {s} | " + " | ".join(v[c] for c in cols) + " |" for s, v in table.items()]
    return "\n".join(out) + "\n"


def main() -> None:
    test = read("data/final/test.jsonl")
    res = {"detector (test 1, detector threshold)": detector_slices(test),
           "retrieval (25-row answer key)": retrieval_slices(read("data/retrieval_eval.jsonl")),
           "memos (16 flagged test messages)": memo_slices(test)}
    md = "## Slices (small samples: read counts)\n\n" + "\n".join(to_md(t, tb) for t, tb in res.items())
    (ROOT / "reports/ch4_slices.json").write_text(json.dumps(res, indent=2))
    (ROOT / "reports/ch4_slices.md").write_text(md)
    print(md)
    print("saved -> reports/ch4_slices.json, reports/ch4_slices.md")


if __name__ == "__main__":
    main()
