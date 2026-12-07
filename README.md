# nutpred

Code for **"Predicting the Calcium, Dietary Fiber, and Iron Contents in Branded Snack Foods Using Hybrid Ingredient Representations and Knowledge-Guided Features"** (Seoyun Jang, 2026).

nutpred predicts the **calcium, dietary fiber and iron** content of branded foods from information already on the label: the nutrition panel and the ingredient list.

![Graphical abstract: ingredient list preprocessing, selection of the 100 most frequent ingredients, and the embedding, binary and positional-score features](data/graphical_abstract.png)

## Overview

Each model conditions on a base nutrition panel (`nut8`, or `nut3` = carbohydrate, total fat, protein) plus any of:

- **ingredient features** from the ingredient list: binary presence (`binary`), positional score (`score`) and UMAP-reduced text embeddings (`umap_<d>`, 20 dimensions by default);
- **knowledge-guided features** (optional): `<target>_ing_pred`, an auxiliary prediction from a constrained ingredient-ratio optimization over USDA SR Legacy reference profiles (`--method opt`), the same with predicted processing yield factors in the total-mass constraint (`--method yf_opt`), or the unweighted reference sum (`--method sum`);
- **fortification flags** (optional): `<nutrient>_fortified`, from matching a fortificant list you supply against the ingredient statement, and optionally `high_<nutrient>` ("naturally nutrient-rich"), your own per-product annotation.

Knowledge-guided and fortification features are added per target: the calcium model gets only the calcium columns, and so on. Models are XGBoost, either single-stage or a two-stage **hurdle model** (a zero / non-zero classifier, then a regressor for non-zero values), tuned with Optuna. Six other model families are available for comparison.

## Installation

```bash
git clone https://github.com/sarahjang15/nutpred-paper.git
cd nutpred-paper
pip install -r requirements.txt      # Python 3.11; the versions used in the paper
pip install -e . --no-deps           # optional: makes `python -m nutpred.…` work from any directory
```

Input and output files can live anywhere; nothing has to sit inside the repository.

## Data

The analysis uses the USDA FoodData Central **Branded Foods** database (April 2025 release), **SR Legacy** (April 2018) and the USDA **Ingredient Thesaurus**, all available from <https://fdc.nal.usda.gov/download-datasets/>.

| File in `data/` | Contents |
|---|---|
| `food_df.example.csv` | 100 real products drawn from the cohort (seed 42, 12–13 per target zero-pattern cell), with their USDA `fdc_id`, label text and per-100 g panel: the input columns only. Ingredient features are built from it by the pipeline below. |
| `thesaurus.xlsx` | The complete USDA Ingredient Thesaurus (25,671 rows), unchanged. |
| `ingnut_df.example.csv` | The paper's top-100 snack ingredient reference table (SR Legacy profiles, Supplementary Table S2). For your own data, supply a reference table built from SR Legacy in the same layout. |
| `fortification_lexicon.example.csv` | The fortificant terms the paper's flags were matched with (calcium 16, fiber 19, iron 3). The paper's `high_<nutrient>` flags were annotated manually per ingredient statement and are not distributed. |
| `graphical_abstract.png` | The figure above. |

No OpenAI API key or API output is distributed. `--embed` and `predict_yield_factors` need your own key in a text file (first line), passed as `--api-key-file`.

### Input columns

All nutrient values are **per 100 g**.

`--food-df`, one row per product:

- `fdc_id`, `brand_owner`, `brand_name`, `description`, `ingredients`, `serving_size` (numeric), `serving_size_unit`;
- the eight panel nutrients: `Energy(kcal)`, `Carbohydrate(g)`, `Total fat(g)`, `Protein(g)`, `Sodium(mg)`, `Total sugar(g)`, `Saturated fatty acids(g)`, `Cholesterol(mg)`;
- the three targets: `Calcium(mg)`, `Fiber(g)`, `Iron(mg)`;
- optional: `Trans fatty acids(g)`, used only if you add it to `--validity-nutrients`.

W20-Z converts to per-serving amounts, which needs `serving_size_unit` to be `g`, `grm`, `gm`, `ml` or `mlt`; other units fall back to the exact-zero rule.

`--thesaurus-df`: `Parsed ingredient term` (matched case-insensitively against the parsed ingredients) and `Preferred descriptor`.

`--fortification-lexicon`: `nutrient` (`calcium`, `fiber` or `iron`) and `term`. A product is flagged when any term appears as a whole word, ignoring case, anywhere in `ingredients`, including inside parentheses.

`--rich-flags`: `fdc_id` and any of `high_calcium`, `high_fiber`, `high_iron` (0/1), merged into the table by `fdc_id`. Without it, the `fortifier` feature group uses `<nutrient>_fortified` alone.

`--ingnut-df`: `ing`, then the reference nutrients per 100 g in SR Legacy naming: `Energy`, `Protein`, `Total lipid (fat)`, `Carbohydrate, by difference`, `Sugars, total`, `Fiber, total dietary`, `Calcium, Ca`, `Iron, Fe`, `Sodium, Na`, `Cholesterol`, `Fatty acids, total saturated`. Its rows, in order, are the ingredient vocabulary.

## Quick start

```bash
python -m nutpred.prepare_food_df --food-df data/food_df.example.csv --no-outlier-removal \
  --out-csv food_df.csv
python -m nutpred.build_ingredient_features --food-df food_df.csv --binary --score \
  --thesaurus-df data/thesaurus.xlsx --ingnut-df data/ingnut_df.example.csv \
  --out-csv food_df_features.csv
python run.py --food-df food_df_features.csv --hurdle --ing-feature "none,binary,score" --n-trials 5
```

This builds the binary and score features for the example, trains on it and writes to `./nutpred_outputs` in a couple of minutes, without an OpenAI key. By default `run.py` fits four feature sets — `nut8` alone, `nut8+binary`, `nut8+score`, `nut8+umap_20` — one model per target per set; `umap_20` needs step 2 of the pipeline run with `--api-key-file`. The paper's headline model is the combined set: `--ing-feature "binary+score+umap_20"`.

## Pipeline

Run from the repository root; the commands use the example data. For your own data, replace `data/food_df.example.csv` with your cohort table and drop `--no-outlier-removal`.

```bash
# 1. Validity check, mean + 3 SD target outlier removal, duplicate removal
#    (--no-outlier-removal for a table that is already trimmed, such as the example)
python -m nutpred.prepare_food_df --food-df data/food_df.example.csv --no-outlier-removal \
  --out-csv food_df.csv

# 2. Ingredient features: binary, score and umap_20 (UMAP fit on training rows)
#    (without an OpenAI key, add --binary --score and leave umap_20 out of step 4)
python -m nutpred.build_ingredient_features --food-df food_df.csv \
  --thesaurus-df data/thesaurus.xlsx --ingnut-df data/ingnut_df.example.csv \
  --api-key-file ~/openai_key.txt \
  --out-csv food_df_features.csv

# 3a. (Optional, for --method yf_opt) per-ingredient processing yield factors
python -m nutpred.predict_yield_factors --food-df food_df_features.csv \
  --thesaurus-df data/thesaurus.xlsx --api-key-file ~/openai_key.txt \
  --out-csv food_df_yf.csv

# 3b. (Optional) knowledge-guided features: auxiliary predictions <target>_ing_pred and
#     fortification flags (--fortification-lexicon, --rich-flags)
#       --method opt     ingredient ratios fitted to the declared nut8 panel by constrained
#                        optimization (non-increasing in label order, total mass <= 1), then
#                        applied to the reference calcium, fiber and iron values
#       --method yf_opt  the same, with step 3a's yield factors weighting the mass constraint
#                        (read food_df_yf.csv instead)
#       --method sum     the plain sum of reference values over the product's ingredients
python -m nutpred.build_knowledge_guided_features --food-df food_df_features.csv \
  --thesaurus-df data/thesaurus.xlsx --ingnut-df data/ingnut_df.example.csv --method opt \
  --fortification-lexicon data/fortification_lexicon.example.csv \
  --out-csv food_df_kg.csv

# 4. Train and evaluate the combined hurdle model
#    (add --extra-feature-groups ing_pred to use the step 3b predictions)
python run.py --food-df food_df_kg.csv \
  --hurdle --ing-feature "binary+score+umap_20" \
  --n-trials 100 --n-jobs 16 --shap
```

Each step logs its main steps to the screen and to `logs/<step>_<YYYYMMDD_HHMMSS>.log` next to its output (for `run.py`, inside `--outdir`).

Every step computes the same train/test split from the table it is given (80/20, seed 42, stratified on the targets' zero pattern), so UMAP and the optimizer's scaling are fit on the rows `run.py` trains on. Keep the rows and their order unchanged after step 1.

`build_ingredient_features` builds all three blocks unless `--binary`, `--score` or `--embed` selects some; `--dims 20 100` builds several embedding sizes. `prepare_food_df --validity-nutrients` sets which nutrients the validity rules use (default: energy, carbohydrate, total fat, protein, saturated fat, cholesterol); a rule applies only when all its nutrients are listed. The ingredient steps map the first 20 ingredients of each label through the thesaurus (`--thesaurus-df`); `--no-ingredient-cap` maps all of them. Step 2 also writes the lists behind the features: `parsed_ingredients_full` (every parsed ingredient), `parsed_ingredients` (the first 20) and `mapped_ingredients` (their thesaurus matches; unmatched terms are dropped).

## Repository structure

```
run.py                                  training, evaluation and plots
nutpred/
  prepare_food_df.py                    CLI: validity check, outlier removal, duplicate removal;
                                        the train/test split
  build_ingredient_features.py          CLI: binary / score / embedding features
  predict_yield_factors.py              CLI: per-ingredient processing yield factors (OpenAI API key)
  build_knowledge_guided_features.py    CLI: knowledge-guided predictions (--method opt / yf_opt / sum)
                                        and fortification flags
  preprocess_ingredients.py             ingredient parsing, thesaurus mapping, binary / score encoding
  embed.py                              ingredient-text embeddings (OpenAI API key) and UMAP
  predict.py                            Optuna-tuned models, single-stage and hurdle
  metrics.py                            R², RMSE, W20, W20-Z, EU tolerance
  viz.py                                target distribution, SHAP and observed-vs-predicted plots
data/                                   example products, USDA thesaurus, reference table,
                                        fortificant lexicon, graphical abstract
tests/                                  unit tests (python -m pytest)
requirements.txt, pyproject.toml
```

## Outputs

`run.py` writes to `--outdir` (default `./nutpred_outputs`):

- `metrics.csv` — one row per target and feature set, on the test set: R², RMSE, W20, W20-Z, EU, and for the hurdle model the Stage 1 accuracy, F1, test AUROC, cross-validated AUROC and threshold;
- `predictions.csv` — every product with its split, `n_ingredients`, serving size, targets and predictions (plus Stage 1 zero probabilities for the hurdle model);
- `target_distributions.png`, `observed_vs_predicted_<feature set>.png` (W20, W20-Z and EU tolerance), and `shap_<feature set>.png` with `--shap`;
- `config.json` and `logs/run_<YYYYMMDD_HHMMSS>.log`.

## Citation

To be added.

## License

To be added.

## Contact

Seoyun Jang (syjang115@snu.ac.kr) or open an issue on this repository.
