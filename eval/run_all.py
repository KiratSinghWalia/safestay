"""SafeStay evaluation harness: re-run every measurement with one command.

Usage (from the repo root):
    uv run python -m eval.run_all              # all steps, LLM calls blocked (cache only)
    uv run python -m eval.run_all --allow-llm  # let cache misses call Claude (costs money)
    uv run python -m eval.run_all --from verify  # start at a later step

Each step runs one existing module as its own process, in order, and the run stops
at the first failure. At the end, reports/run_manifest.json records what produced
the numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MEMO_CACHE = ROOT / "cache" / "memos"

# ---------------------------------------------------------------------------
# CONFIG (AI-drafted: check each value matches your code; you own these)
# ---------------------------------------------------------------------------
CONFIG = {
    "detector_version": "v1",
    "flag_threshold": 0.40,          # detector score at which a message is flagged
    "retriever": "bm25+label",
    "top_k_rules": 3,
    "llm_model": os.getenv("LLM_MODEL", "claude-haiku-5-5"),
    "prompt_version": "v3",
    "max_memo_attempts": 3,
    "nli_model": "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    "nli_threshold": 0.5,
}

# Inputs whose exact content decides the numbers: their hashes go in the manifest.
INPUT_FILES = [
    "data/final/train.jsonl",
    "data/final/val.jsonl",
    "data/final/test.jsonl",
    "data/minimal_pairs.jsonl",
    "data/retrieval_eval.jsonl",
    "data/claim_labels.jsonl",
    "data/claim_labels_v2.jsonl",
    "policy/rules.yml",
    "artifacts/detector_meta.json",
]

# (name, command, output file that must be (re)written by this step)
STEPS = [
    ("tests",     ["-m", "pytest", "-q"],               None),
    ("detector",  ["-m", "detect.report"],              "reports/ch2_eval.json"),
    ("costs",     ["-m", "eval.costs"],                 "reports/ch4_costs.json"),
    ("retrieval", ["-m", "copilot.retrieval_eval"],     "reports/ch3_retrieval.json"),
    ("memos",     ["-m", "copilot.run_batch"],          "reports/ch3_memos.jsonl"),
    ("verify",    ["-m", "copilot.verify"],             "reports/ch3_verification.jsonl"),
    ("claims",    ["-m", "copilot.claim_eval"],         "reports/ch3_claim_eval.json"),
    ("report",    ["-m", "copilot.report"],             "reports/ch3_eval.md"),
    ("slices",    ["-m", "eval.slices"],                "reports/ch4_slices.json"),
]


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def cache_snapshot() -> dict[str, float]:
    """file name -> modified time, so we see new AND overwritten memos."""
    return {p.name: p.stat().st_mtime for p in MEMO_CACHE.glob("*")} if MEMO_CACHE.exists() else {}


def run_step(name: str, cmd: list[str], output: str | None, env: dict) -> dict:
    print(f"\n=== {name}: python {' '.join(cmd)}", flush=True)
    start = time.time()
    out_path = ROOT / output if output else None
    before = out_path.stat().st_mtime if out_path and out_path.exists() else None

    proc = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env)
    seconds = round(time.time() - start, 1)

    if proc.returncode != 0:
        raise SystemExit(f"\n✗ step '{name}' failed (exit {proc.returncode}). Fix it, then "
                         f"re-run with: uv run python -m eval.run_all --from {name}")
    if out_path:
        after = out_path.stat().st_mtime if out_path.exists() else None
        if after is None or after == before:
            raise SystemExit(f"\n✗ step '{name}' ran but did not write {output}.")
    print(f"✓ {name} ({seconds}s)", flush=True)
    return {"step": name, "command": " ".join(cmd), "output": output,
            "output_sha256": sha256(out_path) if out_path else None, "seconds": seconds}


def main() -> None:
    names = [s[0] for s in STEPS]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-llm", action="store_true",
                    help="let memo cache misses call the API (costs money)")
    ap.add_argument("--from", dest="start", choices=names, default=names[0],
                    help="start at this step")
    args = ap.parse_args()

    REPORTS.mkdir(exist_ok=True)
    env = dict(os.environ)
    if not args.allow_llm:
        # An empty key that is already set stops python-dotenv from loading the real one,
        # so any cache miss fails loudly instead of spending money.
        env["ANTHROPIC_API_KEY"] = ""

    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    if dirty:
        print("! warning: uncommitted changes to tracked files; the manifest will say dirty=true")

    cache_before = cache_snapshot()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    results = []
    for name, cmd, output in STEPS[names.index(args.start):]:
        results.append(run_step(name, cmd, output, env))
    cache_after = cache_snapshot()
    written = sorted(n for n, t in cache_after.items() if cache_before.get(n) != t)

    manifest = {
        "started_utc": started,
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": dirty,
        "python": platform.python_version(),
        "llm_calls_allowed": args.allow_llm,
        "memo_cache": {"files": len(cache_after), "written_this_run": written},
        "config": CONFIG,
        "input_sha256": {f: sha256(ROOT / f) for f in INPUT_FILES},
        "steps": results,
    }
    (REPORTS / "run_manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n✓ all {len(results)} steps done. Manifest: reports/run_manifest.json")
    print(f"  commit {manifest['git_commit']}{' (dirty)' if dirty else ''} · "
          f"LLM memos written this run: {len(written)}")


if __name__ == "__main__":
    main()
