"""Per-ingredient processing yield factors predicted with gpt-4o, for build_knowledge_guided_features --method yf_opt.

    python -m nutpred.predict_yield_factors --food-df food_df_features.csv \\
        --api-key-file ~/openai_key.txt --out-csv food_df_yf.csv

Writes a yield_factors column: one value in (0, 1] per mapped ingredient, in list order.
Only the eight base panel nutrients are sent; the target nutrients never are.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd

from nutpred import start_log
from nutpred.embed import read_api_key
from nutpred.prepare_food_df import NUT8
from nutpred.preprocess_ingredients import INGREDIENT_CAP, map_ingredients

REPO = Path(__file__).resolve().parents[1]
YF_COL = "yield_factors"
MODEL = "gpt-4o"
MIN_YF, MAX_YF = 0.05, 1.0

SYSTEM_PROMPT = """You are a food science expert specializing in food processing and yield factor prediction. Your task is to predict yield factors for ingredients in processed food products.

YIELD FACTOR DEFINITION:
- Yield factor (YF) = (ingredient weight in final product) / (original weight in raw ingredients)
- YF < 1.0: Weight loss during processing (cooking, evaporation, degradation)
- YF = 1.0: No weight change (already processed ingredients)

CRITICAL RULES FOR YF CALCULATION:
1. YIELD VALUES MUST NEVER EXCEED 1.0 (YF <= 1.0)
2. INGREDIENT STATE INTERPRETATION:
   - If ingredient name has NO state descriptors (like "DRIED", "FLOUR", "POWDER"), assume RAW/FRESH state
   - Examples: "CORN" -> raw corn, "WHEAT FLOUR" -> dried flour state

FOOD PROCESSING CONTEXT:
- Deep frying: Oil absorption increases fat content, but YF for oil <= 1.0
- Baking/cooking: Water loss, nutrient degradation (YF < 1.0)
- Drying: Concentration of nutrients (YF <= 1.0)
- Raw ingredients: Significant loss during processing (YF < 1.0)
- Processed ingredients (flour, oil, salt): Minimal change (YF ~ 1.0)
"""


def build_prompt(description: str, panel: Dict[str, float], ingredients: List[str],
                 brand_name: str, brand_owner: str, category: str) -> str:
    panel_str = "\n".join(f"- {k}: {v}" for k, v in panel.items())
    ing_str = "\n".join(f"  {i + 1}. {ing}" for i, ing in enumerate(ingredients))
    return f"""Analyze this snack product and assign one yield factor to each ingredient.

PRODUCT: FOOD PRODUCT: {description}
BRAND: BRAND: {brand_name}
BRAND OWNER: BRAND OWNER: {brand_owner}
CATEGORY: {category}

TARGET NUTRITION (final product per 100g):
{panel_str}

INGREDIENTS (in order of predominance):
{ing_str}

TASK:
1. Infer the most likely processing method.
2. Assign one yield factor (YF) per ingredient.

IMPORTANT DOMAIN ANCHORS:
- Potato chips / kettle chips / root-vegetable chips:
  raw potato or similar raw slice ingredients usually end up around YF 0.20-0.35 after frying because of major water loss.
- Tortilla / corn chips:
  main corn base is usually lower than 1.0; often around 0.55-0.85 depending on whether it behaves like hydrated masa versus a drier processed corn base.
- Pretzels / crackers / baked flour snacks:
  flour/starch bases are usually much higher, often around 0.90-0.98.
- Oils, salts, sugars, acids, flavors, dried seasonings:
  usually near 0.95-1.0.

RAW VS PROCESSED:
- Processed/dry ingredients (FLOUR, POWDER, STARCH, MEAL, OIL, SALT, SUGAR, DEXTROSE, DRIED) usually retain mass.
- Raw/high-moisture ingredients lose much more mass during frying, baking, roasting, or drying.

CRITICAL RULES:
- Yield factors are (final weight) / (raw weight).
- 0 < YF <= {MAX_YF:.2f}.
- Do not assign implausibly high YF to raw fried potatoes or similar raw chip bases.
- Return short output only. Do not include long reasoning per ingredient.

Respond ONLY with valid JSON in this format:
{{
  "analysis": "1 short sentence",
  "processing_method": "deep_frying/kettle_cooking/air_frying/baking/extrusion/roasting/popping/drying/fermentation",
  "confidence": "High/Medium/Low",
  "yield_factors": {{
    "POTATO": 0.25,
    "OIL, SUNFLOWER": 0.98,
    "SODIUM CHLORIDE": 1.0
  }}
}}"""


def _json_block(text: str) -> str:
    if "```json" in text:
        return text.split("```json")[1].split("```")[0].strip()
    if "```" in text:
        return text.split("```")[1].split("```")[0].strip()
    return text.strip()


def predict_row(client, prompt: str, retries: int = 3) -> Dict[str, float]:
    for attempt in range(1, retries + 1):
        try:
            rsp = client.chat.completions.create(
                model=MODEL, temperature=0.3,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}])
            payload = json.loads(_json_block(rsp.choices[0].message.content or ""))
            out = {}
            for name, val in (payload.get("yield_factors") or {}).items():
                if isinstance(val, dict):
                    val = val.get("yield_factor")
                try:
                    v = float(val)
                except (TypeError, ValueError):
                    continue
                if v == v and v > 0:
                    out[str(name).strip().upper()] = round(min(max(v, MIN_YF), MAX_YF), 3)
            return out
        except Exception:
            if attempt < retries:
                time.sleep(2 ** attempt)
    return {}


def align(tokens: List[str], predicted: Dict[str, float]) -> List[float]:
    """One yield factor per token; a token the model did not return gets 1.0."""
    out = []
    for t in tokens:
        key = str(t).strip().upper()
        v = predicted.get(key)
        if v is None:
            v = next((kv for k, kv in predicted.items() if k.startswith(key) or key.startswith(k)), None)
        out.append(float(v) if v is not None else 1.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--food-df", type=Path, required=True)
    ap.add_argument("--api-key-file", type=Path, required=True,
                    help="text file whose first line is an OpenAI API key")
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--thesaurus-df", type=Path, default=REPO / "data/thesaurus.xlsx")
    ap.add_argument("--no-ingredient-cap", action="store_true",
                    help=f"map every ingredient instead of the first {INGREDIENT_CAP}")
    args = ap.parse_args()

    from openai import OpenAI

    log = start_log(args.out_csv.parent, "predict_yield_factors")
    client = OpenAI(api_key=read_api_key(args.api_key_file))
    log.info("Reading %s", args.food_df)
    df = pd.read_csv(args.food_df, low_memory=False)
    _, mapped = map_ingredients(df, pd.read_excel(args.thesaurus_df),
                                cap=None if args.no_ingredient_cap else INGREDIENT_CAP)
    log.info("requesting yield factors for %s products with mapped ingredients",
             f"{sum(bool(t) for t in mapped):,}")

    values = []
    for (_, row), tokens in zip(df.iterrows(), mapped):
        if not tokens:
            values.append([])
            continue
        prompt = build_prompt(str(row.get("description", "")), {c: row[c] for c in NUT8}, tokens,
                              str(row.get("brand_name", "")), str(row.get("brand_owner", "")),
                              str(row.get("branded_food_category", "")))
        values.append([round(v, 3) for v in align(tokens, predict_row(client, prompt))])
    df[YF_COL] = [str(v) for v in values]

    df.to_csv(args.out_csv, index=False)
    log.info("Wrote %s (%s yield factors)", args.out_csv, f"{sum(map(len, values)):,}")


if __name__ == "__main__":
    main()
