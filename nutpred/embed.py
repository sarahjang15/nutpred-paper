"""Ingredient-text embeddings (OpenAI) reduced with UMAP fit on training rows."""
from __future__ import annotations

import ast
import time
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

EMBED_MODEL = "text-embedding-3-small"
EMBED_PROMPT = ("Ingredients listed in descending order by quantity (from most to least); "
                "parentheses indicate sub-ingredients: ")
UMAP_N_NEIGHBORS = 30
UMAP_MIN_DIST = 0.05


def read_api_key(path: Path) -> str:
    lines = Path(path).expanduser().read_text().strip().splitlines()
    if not lines or not lines[0].strip():
        raise SystemExit(f"{path}: no API key on the first line")
    return lines[0].strip()


def embed_texts(texts: List[str], api_key: str, batch_size: int = 256, max_retries: int = 5) -> np.ndarray:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    out = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        for attempt in range(max_retries):
            try:
                response = client.embeddings.create(model=EMBED_MODEL, input=batch)
                break
            except Exception:
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
        out.extend(item.embedding for item in response.data)
    return np.asarray(out, dtype=np.float32).astype(np.float64)


def fit_umap(X: np.ndarray, dims: Iterable[int], train_mask: np.ndarray, seed: int = 42) -> Dict[int, np.ndarray]:
    """UMAP per dimensionality, fit on train rows; every other row is transformed."""
    from umap import UMAP

    train_mask = np.asarray(train_mask, dtype=bool)
    out = {}
    for d in dims:
        reducer = UMAP(n_components=int(d), n_neighbors=UMAP_N_NEIGHBORS,
                       min_dist=UMAP_MIN_DIST, random_state=int(seed))
        coords = np.empty((len(X), int(d)))
        coords[train_mask] = reducer.fit_transform(X[train_mask])
        if (~train_mask).any():
            coords[~train_mask] = reducer.transform(X[~train_mask])
        out[int(d)] = coords
    return out


def embedding_columns(food_df: pd.DataFrame, dims: Iterable[int], api_key: str,
                      train_mask: np.ndarray, seed: int = 42) -> pd.DataFrame:
    """One ``umap_<d>`` column per dimensionality, each cell a list of d floats."""
    n_train = int(np.asarray(train_mask, dtype=bool).sum())
    too_large = [d for d in dims if int(d) >= n_train - 1]
    if too_large:
        raise SystemExit(f"UMAP to {too_large} dimensions needs more training rows than that "
                         f"({n_train} available)")
    prompts = (EMBED_PROMPT + food_df["ingredients"].fillna("").astype(str)).tolist()
    unique = list(dict.fromkeys(prompts))
    vectors = embed_texts(unique, api_key)
    row = {t: i for i, t in enumerate(unique)}
    X = vectors[[row[t] for t in prompts]]
    reduced = fit_umap(X, dims, train_mask, seed)
    return pd.DataFrame({f"umap_{d}": [str(np.round(r, 6).tolist()) for r in coords]
                         for d, coords in reduced.items()}, index=food_df.index)


def parse_vector(cell) -> List[float] | None:
    if isinstance(cell, (list, tuple, np.ndarray)):
        return [float(x) for x in cell]
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return None
    parsed = ast.literal_eval(str(cell))
    return [float(x) for x in parsed] if parsed else None


def expand_vector_column(food_df: pd.DataFrame, col: str) -> pd.DataFrame:
    """``umap_<d>`` list cells -> columns ``umap_<d>_1 .. umap_<d>_<d>`` (NaN where absent)."""
    d = int(col.rsplit("_", 1)[1])
    rows = [parse_vector(c) for c in food_df[col]]
    bad = sum(r is not None and len(r) != d for r in rows)
    if bad:
        raise ValueError(f"{col}: {bad} cells do not hold {d} values")
    mat = np.array([r if r is not None else [np.nan] * d for r in rows], dtype=float)
    return pd.DataFrame(mat, columns=[f"{col}_{i + 1}" for i in range(d)], index=food_df.index)
