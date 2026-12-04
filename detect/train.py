
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.metrics import f1_score

from detect.data import DATA_DIR, LABELS, load_split
from detect.evaluate import POLICY_HIGH, POLICY_LOW
from detect.inputs import add_input_text
from detect.policy import COSTS
from detect.tfidf_baseline import build_model

ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "detector.joblib"
META_PATH = ARTIFACT_DIR / "detector_meta.json"


def file_sha256(path: Path) -> str:
    """Fingerprint of a data file: if the file changes, this changes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def main() -> None:
    train = add_input_text(load_split("train"))
    val = add_input_text(load_split("val"))

    model = build_model()
    model.fit(train["input_text"], train["primary_label"])
    val_macro = f1_score(val["primary_label"], model.predict(val["input_text"]),
                         labels=LABELS, average="macro", zero_division=0)

    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    meta = {
        "name": "safestay-detector",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": "char_wb TF-IDF + LogisticRegression(class_weight=balanced)",
        "input_format": "[sender_role][booking_status] text",
        "labels": LABELS,
        "trained_on": {"split": "train", "rows": len(train),
                       "sha256": file_sha256(Path(DATA_DIR) / "train.jsonl")},
        "val_macro_f1": round(float(val_macro), 3),
        "policy": {"scam_score": "1 - P(legit)", "allow_below": POLICY_LOW,
                   "block_at_or_above": POLICY_HIGH if POLICY_HIGH <= 1 else None,
                   "costs_rs": COSTS},
        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__},
    }
    META_PATH.write_text(json.dumps(meta, indent=2))

    # Round-trip check: the saved file must give exactly the same answers as the model in memory.
    reloaded = joblib.load(MODEL_PATH)
    same = np.allclose(reloaded.predict_proba(val["input_text"]), model.predict_proba(val["input_text"]))
    size_mb = MODEL_PATH.stat().st_size / 1e6
    print(f"saved {MODEL_PATH} ({size_mb:.1f} MB) and {META_PATH}")
    print(f"val macro-F1 = {val_macro:.3f}   reload gives identical probabilities: {same}")


if __name__ == "__main__":
    main()