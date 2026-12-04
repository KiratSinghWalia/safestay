
import argparse
import json
from pathlib import Path

import joblib

from detect.extract import extract
from detect.inputs import build_input_text
from detect.train import META_PATH, MODEL_PATH


class Detector:
    def __init__(self, model, meta: dict):
        self.model = model
        self.meta = meta
        self.allow_below = meta["policy"]["allow_below"]
        self.block_at = meta["policy"]["block_at_or_above"]  # None = never auto-block

    @classmethod
    def load(cls, model_path: Path = MODEL_PATH, meta_path: Path = META_PATH) -> "Detector":
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} not found. Run: uv run python -m detect.train")
        return cls(joblib.load(model_path), json.loads(Path(meta_path).read_text()))

    def action_for(self, scam_score: float) -> str:
        """The frozen Lesson 2.4 policy: allow / review / block."""
        if scam_score < self.allow_below:
            return "allow"
        if self.block_at is not None and scam_score >= self.block_at:
            return "block"
        return "review"

    def predict(self, text: str, sender_role: str, booking_status: str) -> dict:
        row = {"text": text, "sender_role": sender_role, "booking_status": booking_status}
        proba = self.model.predict_proba([build_input_text(row)])[0]
        probs = {label: round(float(p), 3) for label, p in zip(self.model.classes_, proba)}
        scam_score = round(1 - probs["legit"], 3)
        evidence = extract(text)
        return {
            "label": max(probs, key=probs.get),
            "probabilities": probs,
            "scam_score": scam_score,
            "action": self.action_for(scam_score),
            "evidence": evidence,
            "has_evidence": any(evidence.values()),
            "model": f"{self.meta['name']} ({self.meta['created_at']})",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score one guest-host message.")
    parser.add_argument("--text", required=True)
    parser.add_argument("--role", default="host", choices=["host", "guest"])
    parser.add_argument("--stage", default="inquiry", choices=["inquiry", "confirmed", "cancelled", "unknown"])
    args = parser.parse_args()
    result = Detector.load().predict(args.text, args.role, args.stage)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()