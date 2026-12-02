import ast
import subprocess
import sys
from pathlib import Path

import pandas as pd

from nutpred.preprocess_ingredients import (
    MAX_SCORE, binary_score_features, clean_ingredient_text, map_ingredients, read_vocabulary,
    restrict_to_vocabulary,
)


def test_cleaning_strips_headers_parentheses_and_duplicates():
    text = ("Ingredients: Enriched Flour (Wheat Flour, Niacin, Reduced Iron), Sugar, "
            "Contains 2% or less of: Salt, Natural Flavors, sugar.")
    assert clean_ingredient_text(text) == ["enriched flour", "sugar", "salt", "natural flavor"]


def test_cleaning_empty_statement():
    assert clean_ingredient_text("   ") == []


def test_mapping_uses_the_thesaurus_and_the_cap():
    thesaurus = pd.DataFrame({"Parsed ingredient term": ["sugar", "salt", "potatoes"],
                              "Preferred descriptor": ["Sugar", "Salt", "Potato"]})
    df = pd.DataFrame({"ingredients": ["Potatoes, Unknown thing, Salt, Sugar"]})
    parsed, mapped = map_ingredients(df, thesaurus, cap=3)
    assert parsed[0] == ["potatoes", "unknown thing", "salt", "sugar"]
    assert mapped[0] == ["POTATO", "SALT"]
    assert map_ingredients(df, thesaurus, cap=None)[1][0] == ["POTATO", "SALT", "SUGAR"]


def test_feature_table_keeps_the_ingredient_lists(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    text = ", ".join(f"item{i}" for i in range(25)) + ", Salt"
    pd.DataFrame({"ingredients": [text, "Potatoes, Unknown thing, Salt"]}).to_csv(tmp_path / "in.csv", index=False)
    pd.DataFrame({"Parsed ingredient term": ["salt", "potatoes", "item0"],
                  "Preferred descriptor": ["Salt", "Potato", "Item"]}).to_excel(tmp_path / "th.xlsx", index=False)
    pd.DataFrame({"ing": ["salt", "potato"]}).to_csv(tmp_path / "ingnut.csv", index=False)
    subprocess.run([sys.executable, "-m", "nutpred.build_ingredient_features", "--food-df", str(tmp_path / "in.csv"),
                    "--thesaurus-df", str(tmp_path / "th.xlsx"), "--ingnut-df", str(tmp_path / "ingnut.csv"),
                    "--binary", "--out-csv", str(tmp_path / "out.csv")], check=True, cwd=repo, capture_output=True)
    out = pd.read_csv(tmp_path / "out.csv")
    lists = {c: out[c].map(ast.literal_eval).tolist()
             for c in ["parsed_ingredients_full", "parsed_ingredients", "mapped_ingredients"]}
    assert len(lists["parsed_ingredients_full"][0]) == 26 and len(lists["parsed_ingredients"][0]) == 20
    assert lists["mapped_ingredients"] == [["ITEM"], ["POTATO", "SALT"]]
    assert lists["parsed_ingredients"][1] == ["potatoes", "unknown thing", "salt"]


def test_binary_and_score_follow_vocabulary_order():
    _, vocab = read_vocabulary(pd.DataFrame({"ing": ["salt", "potato", "sugar", "salt"]}))
    assert vocab == ["SALT", "POTATO", "SUGAR"]
    lists = restrict_to_vocabulary([["POTATO", "OIL", "SALT"]], vocab)
    binary, score = binary_score_features(lists, vocab)
    assert list(binary.columns) == ["binary_SALT", "binary_POTATO", "binary_SUGAR"]
    assert binary.iloc[0].tolist() == [1, 1, 0]
    assert score.iloc[0].tolist() == [MAX_SCORE - 1, MAX_SCORE, 0]
