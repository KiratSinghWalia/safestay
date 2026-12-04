
import argparse

import numpy as np

from copilot.retrieve import build_query, label_safety_net, load_rules, rule_doc

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # same model as Ch2 detect/embed.py


class EmbeddingRetriever:
    def __init__(self, rules: list[dict] | None = None, encoder=None, min_score: float = -1.0):
        """encoder: anything with .encode(list[str], normalize_embeddings=True) -> array.
        min_score: cosine below this is ignored. -1.0 = keep everything (YOUR threshold decision, Step 5)."""
        if encoder is None:
            from sentence_transformers import SentenceTransformer  # slow import, only when needed
            encoder = SentenceTransformer(MODEL_NAME)
        self.encoder = encoder
        self.min_score = min_score
        self.rules = rules or load_rules()
        self.searchable = [r for r in self.rules if r["kind"] != "process"]
        # embed every rule ONCE; each row has length 1, so dot product = cosine similarity
        self.rule_vecs = np.asarray(self.encoder.encode([rule_doc(r) for r in self.searchable],
                                                        normalize_embeddings=True))

    def search(self, text: str, label: str | None = None, evidence: dict | None = None,
               k: int = 3) -> list[dict]:
        q = np.asarray(self.encoder.encode([build_query(text, evidence)], normalize_embeddings=True))[0]
        scores = (self.rule_vecs @ q).tolist()
        return label_safety_net(self.searchable, scores, label, k, self.min_score)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()
    for h in EmbeddingRetriever().search(args.text, args.label, k=args.k):
        print(f"  {h['rule_id']:<11} {h['score']:<7} via {h['via']}")


if __name__ == "__main__":
    main()