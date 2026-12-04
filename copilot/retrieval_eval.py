
import argparse
import json
from pathlib import Path

from copilot.retrieve import RuleRetriever

EVIDENCE_KEYS = ("phones", "upi_ids", "emails", "urls")


def detector_view(rows: list[dict]) -> dict[str, dict]:
    """Run the Ch2 detector once per row: its label and evidence are what retrieval gets in real use."""
    from detect.detector import Detector
    det = Detector.load()
    out = {}
    for r in rows:
        p = det.predict(r["text"], r["sender_role"], r["booking_status"])
        out[r["message_id"]] = {"label": p["label"], "evidence": p["evidence"]}
    return out


def run(retriever, rows, det, use_label: bool, k: int) -> dict:
    per_row = []
    for r in rows:
        d = det.get(r["message_id"], {"label": None, "evidence": None})
        hits = retriever.search(r["text"], d["label"] if use_label else None, d["evidence"], k=k)
        ids = [h["rule_id"] for h in hits]
        exp = set(r["expected_rules"])
        per_row.append({
            "message_id": r["message_id"], "language": r["language"], "expected": sorted(exp),
            "got": ids, "via": [h["via"] for h in hits],
            "hit@1": bool(exp) and bool(ids) and ids[0] in exp,
            "hit@k": bool(exp) and any(i in exp for i in ids),
            "top_score": hits[0]["score"] if hits else None,
        })

    def recall(rows_, key):
        scored = [x for x in rows_ if x["expected"]]
        return round(sum(x[key] for x in scored) / len(scored), 3) if scored else None

    summary = {}
    for lang in ("all", "en", "hinglish"):
        sub = per_row if lang == "all" else [x for x in per_row if x["language"] == lang]
        summary[lang] = {"n": sum(1 for x in sub if x["expected"]),
                         "recall@1": recall(sub, "hit@1"), f"recall@{k}": recall(sub, "hit@k")}
    summary["no_rule_rows_top_scores"] = [x["top_score"] for x in per_row if not x["expected"]]
    return {"summary": summary, "rows": per_row}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="data/retrieval_eval.jsonl")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--no-embed", action="store_true", help="skip the embedding retriever")
    ap.add_argument("--out", default="reports/ch3_retrieval.json")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.eval)]
    todo = [r["message_id"] for r in rows if "expected_rules" not in r]
    if todo:
        raise SystemExit(f"rows without expected_rules: {todo}")

    det = detector_view(rows)
    retrievers = {"bm25": RuleRetriever()}
    if not args.no_embed:
        from copilot.embed_retrieve import EmbeddingRetriever
        retrievers["embed"] = EmbeddingRetriever()

    results = {}
    for name, ret in retrievers.items():
        for use_label in (False, True):
            tag = f"{name}{'+label' if use_label else ''}"
            results[tag] = run(ret, rows, det, use_label, args.k)

    k = args.k
    print(f"{'retriever':<13}{'R@1 all':>8}{f'R@{k} all':>9}{f'R@{k} en':>9}{f'R@{k} hing':>11}   top score on no-rule rows")
    for tag, res in results.items():
        s = res["summary"]
        print(f"{tag:<13}{s['all']['recall@1']:>8}{s['all'][f'recall@{k}']:>9}"
              f"{s['en'][f'recall@{k}']:>9}{s['hinglish'][f'recall@{k}']:>11}   {s['no_rule_rows_top_scores']}")
    n = results["bm25"]["summary"]
    print(f"\nrows scored: all={n['all']['n']}  en={n['en']['n']}  hinglish={n['hinglish']['n']}  (small: 1 row = {1/n['all']['n']:.0%})")

    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()