"""Ingredient parsing, thesaurus mapping and binary / positional-score encoding."""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

import pandas as pd

INGREDIENT_CAP = 20
MAX_SCORE = 20
_HELD_PERIOD = '\x00'
_PROTECTED_PERIOD = re.compile(r'(?<=\d)\.(?=\d)|(?<=\bno)\.(?=\s*\d)')
_INITIALISM = re.compile(r'\b(?:[a-z]\.){2,}')

_GLOBAL_ING_HEADER = re.compile(r'(?ix)^\s*(?:[\w&/+\- ]+\s+){0,5}?ingredients?\s*:\s*')
_SECTION_HEADER_ANYWHERE = re.compile(r'(?ix)(?:^|(?<=[.;]))\s*[\w&/+\- ]+\s+ingredients?\s*:\s*')
_MADE_WITH_DELETE = re.compile(r'(?ix)^\s*made\s+with\s+[^,.;()]+?\s+and\s+')
_CONTAINS_PREFIX = re.compile(
    r'''(?ix)^
        \s*
        (?:may\s+)?contains?
        (?:\s+\d+(?:\.\d+)?%?\s*(?:or\s+less|or\s+more)?)?
        (?:\s+of)?
        (?:\s+(?:one\s+or\s+more\s+)?of\s+the\s+following)?
        \s*:\s*
    '''
)
_LESS_THAN_PREFIX = re.compile(
    r'''(?ix)^
        \s*
        (?:and\s+)?less\s+than\s+\d+(?:\.\d+)?%?\s+of
        (?:\s+the\s+following)?
        \s*:\s*
    '''
)
_LESS_THAN_EACH = re.compile(
    r'''(?ix)
        (?:and\s+)?less\s+than\s+\d+(?:\.\d+)?\s+of\s+each\s+of\s+the\s+following\s*:?\s*
        (.+)
    '''
)
_PERCENT = r'(?:\d+(?:\.\d+)?\s*%|(?:\d+(?:\.\d+)?|one|two|three|four|five)\s+percent)'
_QUANTITY_PREFIX = re.compile(
    rf'''(?ix)^\s*(?:and\s+)?
        (?:(?:may\s+)?contains?\s+(?:(?:less|not\s+more)\s+than\s+)?{_PERCENT}
          |(?:less|not\s+more)\s+than\s+{_PERCENT}
          |{_PERCENT}(?=\s*or\s+(?:less|more)))
        \s*(?:or\s+(?:less|more)\s*)?(?:of\s*)?(?:(?:each\s+of\s+)?the\s+following\s*)?:?\s*
    '''
)
_SELECT_ADDED = re.compile(r'\b(?:select|added)\b', flags=re.I)
_ALLERGEN = (r'(?:(?:crustacean\s+)?shellfish|fish|milk|eggs?|wheat|soy(?:beans?)?|peanuts?|tree\s*nuts?|almonds?'
             r'|brazil\s+nuts?|cashews?|coconuts?|hazelnuts?|filberts?|macadamias?(?:\s+nuts?)?|pecans?'
             r'|pine\s+nuts?|pistachios?|walnuts?|sesame(?:\s+seeds?)?)(?:\s+(?:ingredients?|products?))?')
_ALLERGEN_ITEM = re.compile(rf'(?:and\s+|or\s+)?(?:an?\s+)?{_ALLERGEN}')
_ALLERGEN_SECTION = re.compile(r'\b(?:may\s+)?contains?(?:\s+traces\s+of)?\b\s*:?\s*([^.;]*)')


def _hold_periods(text: str) -> str:
    text = _PROTECTED_PERIOD.sub(_HELD_PERIOD, text)
    return _INITIALISM.sub(lambda m: m.group(0).replace('.', _HELD_PERIOD), text)


def _is_allergen_list(body: str) -> bool:
    items = [x.strip() for x in re.split(r'[,()&/]|\band\b|\bor\b', body)]
    items = [x for x in items if x]
    return bool(items) and all(_ALLERGEN_ITEM.fullmatch(x) for x in items)


def _drop_allergen_statements(text: str) -> str:
    return _ALLERGEN_SECTION.sub(lambda m: '' if _is_allergen_list(m.group(1)) else m.group(0), text)


def _split_top_level(text: str) -> List[str]:
    """Split on commas and periods outside () and []; decimal points, "no." before a number and
    initialisms such as "u.s." are kept."""
    parts, buf = [], []
    depth_par = depth_brk = 0
    for c in text:
        if c == '(':
            depth_par += 1
        elif c == ')':
            depth_par = max(depth_par - 1, 0)
        elif c == '[':
            depth_brk += 1
        elif c == ']':
            depth_brk = max(depth_brk - 1, 0)
        elif c in {',', '.'} and depth_par == 0 and depth_brk == 0:
            part = ''.join(buf).strip()
            if part:
                parts.append(part)
            buf = []
            continue
        buf.append(c)
    last = ''.join(buf).strip()
    if last:
        parts.append(last)
    return parts


def _strip_nested(s: str) -> str:
    prev = None
    while prev != s:
        prev, s = s, re.sub(r'\([^()]*\)', '', s)
    prev = None
    while prev != s:
        prev, s = s, re.sub(r'\[[^\[\]]*\]', '', s)
    return s


def clean_ingredient_text(text) -> List[str]:
    """An ingredient statement as an ordered, de-duplicated list of ingredient names; allergen
    declarations such as "contains: wheat, milk." are dropped."""
    text = str(text).strip()
    if not text:
        return []
    text = text.lower()
    text = _MADE_WITH_DELETE.sub('', text)
    text = _GLOBAL_ING_HEADER.sub('', text)
    text = _SECTION_HEADER_ANYWHERE.sub(' ', text)
    text = text.replace('{', '(').replace('}', ')')

    cleaned: List[str] = []
    for part in _split_top_level(_drop_allergen_statements(_hold_periods(text))):
        ing = part.replace(_HELD_PERIOD, '.').strip()
        if not ing:
            continue
        tildes = ing.replace(" ", "")
        if re.fullmatch(r'~+', tildes):
            cleaned.extend(["~"] * len(tildes))
            continue
        m = _LESS_THAN_EACH.match(ing)
        if m:
            ing = m.group(1).strip()
        before = ing
        ing = _QUANTITY_PREFIX.sub('', ing)
        ing = _CONTAINS_PREFIX.sub('', ing)
        ing = _LESS_THAN_PREFIX.sub('', ing)
        if ing != before and not ing:
            continue
        ing = re.sub(r'\(\s*(?:may\s+)?contains?.*?\)', '', ing, flags=re.I)
        ing = _strip_nested(ing)
        ing = re.sub(r'^(?:and\/or|and or|and|or|andor)\s+', '', ing)
        ing = re.sub(r'^\s*(?:made\s+of|made\s+from)\s*:\s*', '', ing)
        ing = re.sub(r'^\s*(?:includes?|including|containing)\s*:\s*', '', ing)
        ing = re.sub(r'^\s*if[^,;]*', '', ing)
        ing = re.sub(r'^\s*\d+(?:\.\d+)?%?\s*(?:or\s+less|or\s+more)?\s*(?:of\s*:?)\s*', '', ing)
        ing = re.sub(r'[^a-z0-9\s\-&/#.]', '', ing).strip()
        ing = re.sub(r'\s+', ' ', ing)
        ing = ing.replace('andor', 'and/or')
        ing = _SELECT_ADDED.sub('', ing)
        ing = re.sub(r'\s+', ' ', ing).strip()
        if ing in ('natural flavors', 'natural flavoring'):
            ing = 'natural flavor'
        if ing == 'thiamine mononitrate':
            ing = 'thiamin mononitrate'
        ing = re.sub(r'(?:\s+(?:and|or|and\/or))+$', '', ing)
        if ing:
            cleaned.append(ing)
    return list(dict.fromkeys(cleaned))


def _normalize_term(term) -> str:
    text = _SELECT_ADDED.sub("", str(term).strip().lower())
    return re.sub(r"\s+", " ", text).strip()


def thesaurus_mapping(thesaurus: pd.DataFrame) -> Dict[str, str]:
    """Normalized surface term -> preferred descriptor."""
    mapping: Dict[str, str] = {}
    raw = dict(zip(thesaurus["Parsed ingredient term"], thesaurus["Preferred descriptor"]))
    for term, descriptor in raw.items():
        if pd.isna(term) or pd.isna(descriptor):
            continue
        key = _normalize_term(term)
        if key:
            mapping[key] = str(descriptor)
    return mapping


def _map_term(term: str, mapping: Dict[str, str]):
    key = _normalize_term(term)
    for candidate in (key, str(term).strip().lower(), re.sub(r"\s+", " ", key.replace(".", " ")).strip()):
        if candidate and candidate in mapping:
            return mapping[candidate].upper()
    return None


def map_ingredients(food_df: pd.DataFrame, thesaurus: pd.DataFrame,
                    cap: int | None = INGREDIENT_CAP) -> Tuple[List[List[str]], List[List[str]]]:
    """Per product: the parsed ingredient list, and the thesaurus-mapped list of its first ``cap`` entries."""
    mapping = thesaurus_mapping(thesaurus)
    parsed = [clean_ingredient_text(x) if isinstance(x, str) else [] for x in food_df["ingredients"]]
    mapped = []
    for lst in parsed:
        head = lst[:cap] if cap else lst
        mapped.append([m for m in (_map_term(t, mapping) for t in head) if m is not None])
    return parsed, mapped


def read_vocabulary(ingnut_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Reference table with duplicate ingredients dropped, and its ingredient names in row order."""
    ingnut_df = ingnut_df.drop_duplicates(subset=["ing"], keep="first").reset_index(drop=True)
    return ingnut_df, [str(x).upper() for x in ingnut_df["ing"]]


def restrict_to_vocabulary(mapped: List[List[str]], vocab: List[str]) -> List[List[str]]:
    vocab_set = set(vocab)
    return [[t for t in (str(x).upper() for x in lst) if t in vocab_set] for lst in mapped]


def binary_score_features(mapped_in_vocab: List[List[str]], vocab: List[str],
                          index=None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """binary_<ing>: presence; score_<ing>: MAX_SCORE minus its first position among the first MAX_SCORE."""
    binary, score = [], []
    for lst in mapped_in_vocab:
        present = set(lst)
        binary.append([int(ing in present) for ing in vocab])
        sc = dict.fromkeys(vocab, 0)
        for pos, ing in enumerate(lst[:MAX_SCORE]):
            if not sc[ing]:
                sc[ing] = MAX_SCORE - pos
        score.append([sc[ing] for ing in vocab])
    binary_df = pd.DataFrame(binary, columns=[f"binary_{c}" for c in vocab], index=index)
    score_df = pd.DataFrame(score, columns=[f"score_{c}" for c in vocab], index=index)
    return binary_df, score_df
