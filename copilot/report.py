
import json
from pathlib import Path

from copilot.claim_eval import evaluate

RUNS = [  # (name, verdicts, labels)
    ("memos v2 + checker v1 (plain NLI)", "reports/ch3_verification_v1.jsonl", "data/claim_labels_v2.jsonl"),
    ("memos v2 + checker v2 (rule check)", "reports/v2/ch3_verification.jsonl", "data/claim_labels_v2.jsonl"),
    ("memos v3 + checker v2 (final)", "reports/ch3_verification.jsonl", "data/claim_labels.jsonl"),
]

LIMITS = [
    "Small samples: 25 retrieval rows, 16 memos, 48-55 claims. One claim is about 2 percentage points.",
    "Claim labels were drafted by the AI assistant and checked by me; 3 labels are marked UNSURE.",
    "Policy rules were written after seeing some test messages (mild leakage that flatters retrieval).",
    "Most remaining memo errors are in Hinglish conversations (5 of 6 in the final run).",
    "The checker only checks what a memo SAYS: rules the memo leaves out (e.g. CONTACT-02, PHISH-01) are not caught.",
    "The LLM still sometimes cites a rule while saying it may not apply (a 'hedge'); a code guard is planned.",
    "Summary sentences cause most false alarms: NLI struggles with paraphrase, 'only', and Hinglish premises.",
    "Synthetic data only; UPI IDs and links use fake/.example domains.",
]


def _load_json(path: str):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def memo_summary(path: str = "reports/ch3_memos.jsonl") -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    rows = [json.loads(line) for line in p.open()]
    ok = sum((r["true_label"] == "legit") == (r["memo_action"] == "allow") for r in rows)
    return {"memos": len(rows), "action_matches_truth": ok,
            "with_problems_after_retries": sum(bool(r["problems"]) for r in rows),
            "first_try": sum(r["attempts"] == 1 for r in rows)}


def build() -> dict:
    out = {"retrieval": None, "memos": memo_summary(), "fact_check": {}, "limits": LIMITS}
    ret = _load_json("reports/ch3_retrieval.json")
    if ret:
        out["retrieval"] = {tag: {k: v for k, v in res["summary"].items() if k != "no_rule_rows_top_scores"}
                            for tag, res in ret.items()}
    for name, verdicts, labels in RUNS:
        if Path(verdicts).exists() and Path(labels).exists():
            res = evaluate(verdicts, labels)
            if res["all"]["claims"] == 0:
                print(f"WARNING: '{name}': no claim in {verdicts} matches a label in {labels} "
                      f"({res['unlabeled']} unmatched) -> skipped")
                continue
            out["fact_check"][name] = res
        else:
            print(f"WARNING: '{name}': missing {verdicts if not Path(verdicts).exists() else labels} -> skipped")
    return out


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def to_markdown(r: dict) -> str:
    md = ["# SafeStay Chapter 3: Copilot evaluation", "",
          "Synthetic data only. Small samples: read counts, not just percentages.", ""]
    md += ["## 1. Retrieval (policy rules for a message)", ""]
    if r["retrieval"]:
        md += ["| retriever | n | recall@1 | recall@3 | recall@3 en | recall@3 Hinglish |", "|---|---|---|---|---|---|"]
        for tag, s in r["retrieval"].items():
            md.append(f"| {tag} | {s['all']['n']} | {s['all']['recall@1']} | {s['all']['recall@3']} | "
                      f"{s['en']['recall@3']} | {s['hinglish']['recall@3']} |")
        md += ["", "Chosen: BM25 + detector label as a safety net (label can add a rule, never replace one).", ""]
    else:
        md += ["(reports/ch3_retrieval.json not found)", ""]

    md += ["## 2. Memos (prompt v3, flagged test messages)", ""]
    m = r["memos"]
    md += [f"- memos: {m['memos']}, recommended action matches truth: {m['action_matches_truth']}/{m['memos']}",
           f"- passed schema + grounding on first try: {m['first_try']}/{m['memos']}, "
           f"still failing after retries: {m['with_problems_after_retries']}", ""] if m else ["(memos not found)", ""]

    md += ["## 3. Fact-checking memo sentences (hallucination rate)", "",
           "| run | claims | false | flagged | caught | missed | false alarms | precision | recall | "
           "false before | unmarked after |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, res in r["fact_check"].items():
        a = res["all"]
        md.append(f"| {name} | {a['claims']} | {a['false']} | {a['flagged']} | {a['caught']} | {a['missed']} | "
                  f"{a['false_alarms']} | {a['precision']} | {a['recall']} | {_pct(a['error_rate_before'])} | "
                  f"{_pct(a['unmarked_error_rate_after'])} |")
    final = r["fact_check"].get(RUNS[-1][0])
    if final:
        md += ["", "Final run by slice:", "", "| slice | claims | false | flagged | caught | false alarms |",
               "|---|---|---|---|---|---|"]
        for sl in ("summary", "rule", "en", "hinglish"):
            s = final[sl]
            md.append(f"| {sl} | {s['claims']} | {s['false']} | {s['flagged']} | {s['caught']} | {s['false_alarms']} |")
    md += ["", "- false before = share of memo sentences that are wrong;",
           "- unmarked after = share that are wrong AND not flagged by the checker.", ""]

    md += ["## 4. What changed between runs", "",
           "- checker v1 -> v2: rule citations checked with a plain 'behavior' sentence per rule + stage check "
           "(NLI read 'must not X' + 'did X' as a contradiction); fixed evidence-claim routing bug.",
           "- memos v2 -> v3 (prompt): one fact per sentence, asking != sharing, no citing a rule you are unsure of.", ""]
    md += ["## 5. Known limits", ""] + [f"- {x}" for x in r["limits"]] + [""]
    return "\n".join(md)


def main() -> None:
    r = build()
    Path("reports/ch3_eval.json").write_text(json.dumps(r, indent=2))
    Path("reports/ch3_eval.md").write_text(to_markdown(r))
    print(to_markdown(r))
    print("saved -> reports/ch3_eval.json, reports/ch3_eval.md")


if __name__ == "__main__":
    main()