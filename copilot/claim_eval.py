
import argparse
import json
from pathlib import Path


def score(pairs: list[tuple[dict, dict]]) -> dict:
    n = len(pairs)
    false = [(v, l) for v, l in pairs if not l["is_true"]]
    flagged = [(v, l) for v, l in pairs if v["verdict"] != "supported"]
    caught = sum(not l["is_true"] for v, l in flagged)
    return {"claims": n, "false": len(false), "flagged": len(flagged), "caught": caught,
            "missed": len(false) - caught, "false_alarms": len(flagged) - caught,
            "precision": round(caught / len(flagged), 2) if flagged else None,
            "recall": round(caught / len(false), 2) if false else None,
            "error_rate_before": round(len(false) / n, 2) if n else None,
            "unmarked_error_rate_after": round((len(false) - caught) / n, 2) if n else None}


def load_pairs(verdicts_path: str, labels_path: str) -> tuple[list, int]:
    labels = {(l["message_id"], l["claim_id"]): l for l in map(json.loads, open(labels_path))}
    pairs, unlabeled = [], 0
    for r in map(json.loads, open(verdicts_path)):
        for v in r["verdicts"]:
            lab = labels.get((r["message_id"], v["claim_id"]))
            if lab is None or lab["text"] != v["text"]:      # memo changed since labeling -> can't score it
                unlabeled += 1
                continue
            pairs.append(({**v, "language": r["language"]}, lab))
    return pairs, unlabeled


def evaluate(verdicts_path: str, labels_path: str) -> dict:
    pairs, unlabeled = load_pairs(verdicts_path, labels_path)
    slices = {"all": pairs,
              "summary": [p for p in pairs if p[1]["source"] == "summary"],
              "rule": [p for p in pairs if p[1]["source"].startswith("rule:")],
              "en": [p for p in pairs if p[0]["language"] == "en"],
              "hinglish": [p for p in pairs if p[0]["language"] == "hinglish"]}
    return {**{name: score(ps) for name, ps in slices.items()}, "unlabeled": unlabeled}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", default="reports/ch3_verification.jsonl")
    ap.add_argument("--labels", default="data/claim_labels.jsonl")
    ap.add_argument("--out", default="reports/ch3_claim_eval.json")
    args = ap.parse_args()

    results = evaluate(args.verdicts, args.labels)
    cols = ["claims", "false", "flagged", "caught", "missed", "false_alarms", "precision", "recall"]
    print(f"{'slice':<10}" + "".join(f"{c:>13}" for c in cols))
    for name in ("all", "summary", "rule", "en", "hinglish"):
        s = results[name]
        print(f"{name:<10}" + "".join(f"{str(s[c]):>13}" for c in cols))
    a = results["all"]
    print(f"\nfalse claims shown to investigator: before check {a['error_rate_before']:.0%} of claims, "
          f"unmarked after check {a['unmarked_error_rate_after']:.0%}")
    if results["unlabeled"]:
        print(f"skipped {results['unlabeled']} claims with no matching label (memo text changed)")
    print("\nMISSED (false but marked supported):")
    for v, l in load_pairs(args.verdicts, args.labels)[0]:
        if not l["is_true"] and v["verdict"] == "supported":
            print(f"  {l['message_id'][:40]} {l['claim_id']}: {l['note']}")
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()