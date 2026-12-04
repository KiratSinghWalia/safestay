
import time
from pathlib import Path

import numpy as np
import pandas as pd

from detect.data import SPLITS, load_minimal_pairs, load_split

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CACHE_DIR = Path("data/cache")

_model = None  # loaded once, only when needed


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # slow import, so do it lazily
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _keys(df: pd.DataFrame) -> np.ndarray:
    """A key per row: message_id for splits, pair_id + row order for minimal pairs."""
    if "message_id" in df.columns:
        return df["message_id"].astype(str).to_numpy()
    return (df["pair_id"].astype(str) + "#" + df.groupby("pair_id").cumcount().astype(str)).to_numpy()


def embed_frame(df: pd.DataFrame, name: str) -> np.ndarray:
    """Embed df["text"] (raw message, no context prefix). Reuse the cache if the rows match."""
    slug = MODEL_NAME.split("/")[-1]
    path = CACHE_DIR / f"{slug}__{name}.npz"
    keys = _keys(df)
    if path.exists():
        cached = np.load(path, allow_pickle=False)
        if np.array_equal(cached["keys"], keys.astype(str)):
            return cached["emb"]
        print(f"cache for {name} is stale (rows changed), re-embedding")
    emb = _get_model().encode(df["text"].tolist(), batch_size=32, show_progress_bar=True,
                              normalize_embeddings=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, emb=emb, keys=keys.astype(str))
    return emb


def main() -> None:
    frames = {name: load_split(name) for name in SPLITS}
    frames["pairs"] = load_minimal_pairs()
    for name, df in frames.items():
        start = time.time()
        emb = embed_frame(df, name)
        print(f"{name:5} rows={len(df):4}  embedding shape={emb.shape}  ({time.time() - start:.1f}s)")


if __name__ == "__main__":
    main()
