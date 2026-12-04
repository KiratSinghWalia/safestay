
import argparse
import math
import re
from collections import Counter
from pathlib import Path

import yaml

RULES_PATH = Path("policy/rules.yml")


def load_rules(path: Path = RULES_PATH) -> list[dict]:
    return yaml.safe_load(path.read_text())["rules"]


def tokenize(text: str) -> list[str]:
    """lowercase, split on anything that is not a letter or digit ("off_platform" -> off, platform)."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Classic BM25. k1 = how fast repeated words stop adding score; b = how much long docs are penalised."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avg_len = sum(len(d) for d in docs) / len(docs)
        n = len(docs)
        df = Counter(w for d in docs for w in set(d))          # in how many rules each word appears
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}  # rare word = high weight
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            for w in query:
                if w not in tf:
                    continue
                f = tf[w]
                s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg_len))
            out.append(s)
        return out


def rule_doc(rule: dict) -> str:
    """What the search 'sees' for each rule."""
    return f"{rule['title']} {rule['category']} {rule['text']}"


# evidence type -> words that appear in the rules (no stemming, so "phones" would not match "phone")
EVIDENCE_WORDS = {"phones": "phone number", "upi_ids": "upi", "emails": "email", "urls": "link"}


def build_query(text: str, evidence: dict | None = None) -> str:
    """message text + words for the evidence types found. The detector label is NOT added here (see search)."""
    parts = [text]
    if evidence:
        parts += [EVIDENCE_WORDS.get(kind, kind) for kind, items in evidence.items() if items]
    return " ".join(parts)


class RuleRetriever:
    """Decision (Lesson 3.2, option D): search on the TEXT only; the detector label may ADD
    its category's best rule if missing, but can never push a text match out.
    Why: the detector is wrong ~1 in 3 on honest data; missing the broken rule costs more
    than showing one extra rule an investigator can dismiss."""

    def __init__(self, rules: list[dict] | None = None):
        self.rules = rules or load_rules()
        self.searchable = [r for r in self.rules if r["kind"] != "process"]  # REVIEW-01 is always attached later
        self.bm25 = BM25([tokenize(rule_doc(r)) for r in self.searchable])

    def search(self, text: str, label: str | None = None, evidence: dict | None = None,
               k: int = 3) -> list[dict]:
        scores = self.bm25.scores(tokenize(build_query(text, evidence)))
        return label_safety_net(self.searchable, scores, label, k, min_score=0.0)


def label_safety_net(rules: list[dict], scores: list[float], label: str | None,
                     k: int, min_score: float) -> list[dict]:
    """Option D, shared by every retriever: keep the top-k TEXT matches above min_score;
    if none is from the detector label's category, ADD that category's best rule (via label)."""
    ranked = sorted(zip(rules, scores), key=lambda x: -x[1])
    hits = [{"rule_id": r["id"], "score": round(float(s), 3), "via": "text"}
            for r, s in ranked[:k] if s > min_score]
    if label:
        got = {h["rule_id"] for h in hits}
        same_cat = [(r, s) for r, s in ranked if r["category"] == label]
        if same_cat and not any(r["id"] in got for r, _ in same_cat):
            r, s = same_cat[0]
            hits.append({"rule_id": r["id"], "score": round(float(s), 3), "via": "label"})
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--label", default=None, help="detector label, e.g. contact_sharing")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()
    print("query:", build_query(args.text))
    for h in RuleRetriever().search(args.text, args.label, k=args.k):
        print(f"  {h['rule_id']:<11} {h['score']:<7} via {h['via']}")


if __name__ == "__main__":
    main()