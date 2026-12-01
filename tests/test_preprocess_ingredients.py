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


def test_binary_and_score_follow_vocabulary_order():
    _, vocab = read_vocabulary(pd.DataFrame({"ing": ["salt", "potato", "sugar", "salt"]}))
    assert vocab == ["SALT", "POTATO", "SUGAR"]
    lists = restrict_to_vocabulary([["POTATO", "OIL", "SALT"]], vocab)
    binary, score = binary_score_features(lists, vocab)
    assert list(binary.columns) == ["binary_SALT", "binary_POTATO", "binary_SUGAR"]
    assert binary.iloc[0].tolist() == [1, 1, 0]
    assert score.iloc[0].tolist() == [MAX_SCORE - 1, MAX_SCORE, 0]
