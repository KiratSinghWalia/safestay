
from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from detect.evaluate import scrub_artifacts
from detect.inputs import build_input_text

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OUT_DIR = ROOT / "artifacts" / "encoder"
REPORT = ROOT / "reports" / "ch4_detector_compare.json"
LEGIT = "legit"

# AI-drafted, fixed BEFORE looking at test (you own these). Common defaults for small data.
CFG = {
    "max_len": 128,
    "batch_size": 16,
    "lr": 3e-5,
    "epochs": 6,
    "weight_decay": 0.01,
    "warmup_share": 0.1,
    "class_weights": "balanced",   # same idea as LogisticRegression(class_weight="balanced")
    "seeds": [0, 1, 2],
    "flag_threshold": 0.40,        # v1's threshold, used for both so the queues are comparable
}


# ---------------------------------------------------------------- data
def load(split: str) -> pd.DataFrame:
    df = pd.read_json(ROOT / "data" / "final" / f"{split}.jsonl", lines=True)
    return with_input(df)


def with_input(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["x"] = df.apply(build_input_text, axis=1)
    return df


def scrubbed(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].map(scrub_artifacts)
    return with_input(df)


# ---------------------------------------------------------------- shared metrics (both models)
def metrics(df: pd.DataFrame, labels: list[str], scores: np.ndarray) -> dict:
    y, p = df["primary_label"].tolist(), list(labels)
    is_scam = np.array([t != LEGIT for t in y])
    flagged = scores >= CFG["flag_threshold"]
    out = {
        "macro_f1": round(f1_score(y, p, average="macro"), 3),
        "auc_scam_vs_legit": round(roc_auc_score(is_scam, scores), 3) if 0 < is_scam.sum() < len(y) else None,
        "scams_missed_at_thr": int((is_scam & ~flagged).sum()),
        "legit_flagged_at_thr": int((~is_scam & flagged).sum()),
        "scams": int(is_scam.sum()),
        "legit": int((~is_scam).sum()),
    }
    for lang in sorted(df["language"].unique()) if "language" in df else []:
        m = (df["language"] == lang).to_numpy()
        out[f"macro_f1_{lang}"] = round(f1_score(np.array(y)[m], np.array(p)[m], average="macro"), 3)
    return out


def pairs_score(df: pd.DataFrame, labels: list[str]) -> str:
    pair_col = next((c for c in df.columns if "pair" in c.lower()), None)
    if pair_col is None or "primary_label" not in df:
        return "pairs: schema not recognised"
    ok = pd.Series(np.array(labels) == df["primary_label"].to_numpy(), index=df.index)
    per_pair = ok.groupby(df[pair_col]).all()
    return f"{int(per_pair.sum())}/{len(per_pair)}"


def evaluate(predict, splits: dict) -> dict:
    """predict(df) -> (labels, scam_scores). Same code path for v1 and the encoder."""
    res = {}
    for name, df in splits.items():
        labels, scores = predict(df)
        res[name] = pairs_score(df, labels) if name == "pairs" else metrics(df, labels, np.asarray(scores))
    return res


# ---------------------------------------------------------------- v1
def v1_predict():
    from detect.detector import Detector
    det = Detector.load()

    def predict(df):
        outs = [det.predict(r["text"], r["sender_role"], r["booking_status"]) for r in df.to_dict("records")]
        return [o["label"] for o in outs], [o["scam_score"] for o in outs]
    return predict


# ---------------------------------------------------------------- encoder
def train_one(seed: int, train: pd.DataFrame, val: pd.DataFrame, label_list: list[str]):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    l2i = {l: i for i, l in enumerate(label_list)}
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(label_list),
        id2label=dict(enumerate(label_list)), label2id=l2i).to(dev)

    y = torch.tensor([l2i[l] for l in train["primary_label"]])
    counts = torch.bincount(y, minlength=len(label_list)).float()
    weights = len(y) / (len(label_list) * counts.clamp(min=1))
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(dev))
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    bs, n = CFG["batch_size"], len(train)
    total = CFG["epochs"] * math.ceil(n / bs)
    warm = max(1, int(CFG["warmup_share"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))

    predict = encoder_predict(model, tok, dev, label_list)
    best = (-1.0, None, 0)
    texts = train["x"].tolist()
    for ep in range(1, CFG["epochs"] + 1):
        model.train(); t0 = time.time()
        perm = np.random.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True,
                      max_length=CFG["max_len"], return_tensors="pt").to(dev)
            loss = loss_fn(model(**enc).logits, y[idx].to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        labels, _ = predict(val)
        f1 = f1_score(val["primary_label"], labels, average="macro")
        print(f"  seed {seed} epoch {ep}: val macro-F1 {f1:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if f1 > best[0]:
            best = (f1, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}), ep)
    model.load_state_dict(best[1])
    return model, tok, dev, round(best[0], 3), best[2]


def encoder_predict(model, tok, dev, label_list):
    import torch
    legit_i = label_list.index(LEGIT)

    @torch.no_grad()
    def predict(df):
        model.eval()
        probs, texts = [], df["x"].tolist()
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], padding=True, truncation=True,
                      max_length=CFG["max_len"], return_tensors="pt").to(dev)
            probs.append(torch.softmax(model(**enc).logits, -1).float().cpu().numpy())
        p = np.concatenate(probs)
        return [label_list[i] for i in p.argmax(1)], 1 - p[:, legit_i]
    return predict


# ---------------------------------------------------------------- main
def summarise(runs: list[dict]) -> dict:
    """mean and min-max over seeds for every numeric metric."""
    out = {}
    for split in runs[0]:
        if isinstance(runs[0][split], str):
            out[split] = [r[split] for r in runs]
            continue
        out[split] = {}
        for k in runs[0][split]:
            vals = [r[split][k] for r in runs if r[split][k] is not None]
            out[split][k] = {"mean": round(float(np.mean(vals)), 3), "min": min(vals), "max": max(vals)} if vals else None
    return out


def print_table(v1: dict, enc: dict) -> None:
    rows = [("val", "macro_f1"), ("test", "macro_f1"), ("test", "auc_scam_vs_legit"),
            ("test_no_clues", "macro_f1"), ("test_no_clues", "auc_scam_vs_legit"),
            ("test", "scams_missed_at_thr"), ("test", "legit_flagged_at_thr"),
            ("test_no_clues", "scams_missed_at_thr"), ("test_no_clues", "legit_flagged_at_thr")]
    rows += [("test", k) for k in v1["test"] if k.startswith("macro_f1_")]
    print(f"\n{'metric':40} {'v1 TF-IDF':>10}   {'encoder mean [min-max]':>24}")
    for split, k in rows:
        e = enc[split][k]
        etxt = f"{e['mean']} [{e['min']}-{e['max']}]" if e else "-"
        print(f"{split + ' ' + k:40} {str(v1[split][k]):>10}   {etxt:>24}")
    print(f"{'minimal pairs':40} {v1['pairs']:>10}   {', '.join(enc['pairs']):>24}")


def main() -> None:
    train, val, test = load("train"), load("val"), load("test")
    pairs = with_input(pd.read_json(ROOT / "data" / "minimal_pairs.jsonl", lines=True))
    splits = {"val": val, "test": test, "test_no_clues": scrubbed(test), "pairs": pairs}
    label_list = sorted(train["primary_label"].unique())
    print(f"train {len(train)} | val {len(val)} | test {len(test)} | labels {label_list}")

    print("\n== v1 (char TF-IDF + LR), saved model")
    v1 = evaluate(v1_predict(), splits)
    print(f"  sanity check vs Chapter 2: test macro-F1 {v1['test']['macro_f1']} (expect 0.842), "
          f"no clues {v1['test_no_clues']['macro_f1']} (expect 0.671), pairs {v1['pairs']} (expect 5/8)")

    runs, best = [], None
    for seed in CFG["seeds"]:
        print(f"\n== encoder seed {seed}")
        model, tok, dev, val_f1, ep = train_one(seed, train, val, label_list)
        res = evaluate(encoder_predict(model, tok, dev, label_list), splits)
        res["best_epoch"], res["best_val_f1"] = ep, val_f1
        runs.append({k: v for k, v in res.items() if k not in ("best_epoch", "best_val_f1")})
        print(f"  best epoch {ep} (val {val_f1}) -> test macro-F1 {res['test']['macro_f1']}, "
              f"no clues {res['test_no_clues']['macro_f1']}, pairs {res['pairs']}")
        if best is None or val_f1 > best[0]:          # choose the model to keep on VAL, never on test
            best = (val_f1, seed)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
            (OUT_DIR / "meta.json").write_text(json.dumps(
                {"base_model": MODEL_NAME, "seed": seed, "best_epoch": ep, "val_macro_f1": val_f1,
                 "labels": label_list, "cfg": CFG}, indent=2))

    enc = summarise(runs)
    print_table(v1, enc)
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps({"cfg": CFG, "base_model": MODEL_NAME, "v1": v1, "encoder_seeds": runs,
                                  "encoder_summary": enc, "kept_seed": best[1]}, indent=2))
    print(f"\nsaved -> {REPORT.relative_to(ROOT)} ; kept seed {best[1]} (best val) -> {OUT_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
