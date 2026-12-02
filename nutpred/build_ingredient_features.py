"""Build ingredient features: binary presence, positional score and UMAP-reduced embeddings.

    python -m nutpred.build_ingredient_features --food-df food_df.csv \\
        --ingnut-df data/ingnut_df.example.csv --api-key-file ~/openai_key.txt --out-csv food_df_features.csv

All three blocks are built unless --binary, --score or --embed selects some.
Also writes n_ingredients and the ingredient lists the features are built from.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nutpred import start_log
from nutpred.embed import embedding_columns, read_api_key
from nutpred.prepare_food_df import train_mask
from nutpred.preprocess_ingredients import (
    INGREDIENT_CAP, binary_score_features, map_ingredients, read_vocabulary, restrict_to_vocabulary,
)

REPO = Path(__file__).resolve().parents[1]
LIST_COLS = ["parsed_ingredients_full", "parsed_ingredients", "mapped_ingredients"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--food-df", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--thesaurus-df", type=Path, default=REPO / "data/thesaurus.xlsx")
    ap.add_argument("--ingnut-df", type=Path, help="ingredient reference table; its rows are the vocabulary")
    ap.add_argument("--binary", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--dims", type=int, nargs="+", default=[20], help="UMAP dimensionalities (default: 20)")
    ap.add_argument("--api-key-file", type=Path, help="text file whose first line is an OpenAI API key")
    ap.add_argument("--no-ingredient-cap", action="store_true",
                    help=f"map every ingredient instead of the first {INGREDIENT_CAP}")
    ap.add_argument("--random-state", type=int, default=42)
    args = ap.parse_args()

    blocks = {"binary", "score", "embed"} if not (args.binary or args.score or args.embed) else \
        {b for b in ("binary", "score", "embed") if getattr(args, b)}
    if blocks & {"binary", "score"} and args.ingnut_df is None:
        ap.error("--binary/--score need --ingnut-df")
    if "embed" in blocks and args.api_key_file is None:
        ap.error("--embed needs --api-key-file")

    log = start_log(args.out_csv.parent, "build_ingredient_features")
    log.info("Reading %s", args.food_df)
    log.info("blocks: %s; ingredient cap: %s", ", ".join(sorted(blocks)),
             "none" if args.no_ingredient_cap else INGREDIENT_CAP)
    df = pd.read_csv(args.food_df, low_memory=False)
    stale = [c for c in df.columns if c == "n_ingredients" or c in LIST_COLS
             or ("binary" in blocks and c.startswith("binary_"))
             or ("score" in blocks and c.startswith("score_"))
             or ("embed" in blocks and c in {f"umap_{d}" for d in args.dims})]
    df = df.drop(columns=stale)

    cap = None if args.no_ingredient_cap else INGREDIENT_CAP
    parsed, mapped = map_ingredients(df, pd.read_excel(args.thesaurus_df), cap=cap)
    head = [p[:cap] if cap else p for p in parsed]
    log.info("thesaurus %s: matched %s of %s parsed terms", args.thesaurus_df,
             f"{sum(map(len, mapped)):,}", f"{sum(map(len, head)):,}")
    new = [pd.DataFrame({"n_ingredients": [len(p) for p in parsed],
                         "parsed_ingredients_full": [str(p) for p in parsed],
                         "parsed_ingredients": [str(h) for h in head],
                         "mapped_ingredients": [str(m) for m in mapped]}, index=df.index)]
    if blocks & {"binary", "score"}:
        _, vocab = read_vocabulary(pd.read_csv(args.ingnut_df))
        binary, score = binary_score_features(restrict_to_vocabulary(mapped, vocab), vocab, index=df.index)
        new += [b for name, b in (("binary", binary), ("score", score)) if name in blocks]
        log.info("binary/score: vocabulary of %d ingredients", len(vocab))
    if "embed" in blocks:
        mask = train_mask(df, seed=args.random_state)
        new.append(embedding_columns(df, args.dims, read_api_key(args.api_key_file), mask, args.random_state))
        log.info("embeddings: UMAP %s fit on %s train rows", args.dims, f"{int(mask.sum()):,}")

    out = pd.concat([df] + new, axis=1)
    out.to_csv(args.out_csv, index=False)
    log.info("Wrote %s (%s rows, %d cols)", args.out_csv, f"{out.shape[0]:,}", out.shape[1])


if __name__ == "__main__":
    main()
