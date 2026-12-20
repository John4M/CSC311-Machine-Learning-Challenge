"""
pred.py — CSC311 ML Challenge submission
Allowed imports: numpy, pandas, sys, csv, random, basic stdlib (json, os, re, math)
No sklearn, pytorch, tensorflow, or other ML libraries.

Usage (as per example_pred.py):
    from pred import predict_all
    predictions = predict_all("test_set.csv")
"""

import sys
import csv
import random
import json
import os
import re
import math

import numpy as np
import pandas as pd

# ── Load model parameters once at module level ────────────────────────────────
# rf_model.json must be in the same directory as pred.py.

# __file__ is not defined in Jupyter — fall back to cwd
try:
    _DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _DIR = os.getcwd()
_MODEL_PATH = os.path.join(_DIR, 'rf_model.json')

with open(_MODEL_PATH) as _f:
    _M = json.load(_f)

_N_CLASSES   = _M['n_classes']
_TREES       = _M['trees']
_LABEL_MAP   = _M['label_map']      # '0','1','2' -> painting name
_RENAME      = _M['rename_map']     # raw CSV column -> short name
_MODEL_FEATS = _M['model_features'] # ordered structured feature names
_TEXT_COLS   = _M['text_cols']      # ['text_feel', 'text_food', 'text_soundtrack']
_TFIDF       = _M['tfidf']          # col -> {'vocab': {...}, 'idf': {...}}
_CLIP_CAPS   = _M['clip_caps']      # {'num_objects': ..., 'num_colours': ...,
                                    #  'price': ..., 'price_log_median': ...}

# ── Stopwords and stemmer (must match preprocessing exactly) ──────────────────

_STOPWORDS = {
    'a','an','the','and','or','but','in','on','at','to','for','of','with','by',
    'from','is','it','its','be','was','are','were','been','being','have','has',
    'had','do','does','did','will','would','could','should','may','might','shall',
    'can','i','me','my','we','our','you','your','he','she','they','them','his',
    'her','their','this','that','these','those','what','which','who','when',
    'where','how','if','as','so','up','out','not','no','nor','than','then',
    'into','onto','feel','feels','feeling','makes','make','like','also','very',
    'just','about','painting','art','piece','would','could','one','some','more',
    'such','there','here','bit','quite','really','remind','reminds','reminded',
    'think','see','look','seem','somewhat','kind','sort','give','gives','get','got',
}

def _stem(word):
    for suffix in ['ing', 'tion', 'ness', 'ies', 'ed', 'er', 'es', 's']:
        if word.endswith(suffix) and len(word) - len(suffix) > 3:
            return word[:-len(suffix)]
    return word

def _tokenize(text):
    if not isinstance(text, str) or not text.strip():
        return []
    tokens = re.findall(r'[a-z]+', text.lower())
    tokens = [_stem(t) for t in tokens]
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 2]

# ── TF-IDF transform for a single text string ────────────────────────────────

def _tfidf_row(text, vocab, idf):
    """Return a unit-normalised TF-IDF vector of length len(vocab)."""
    vec = [0.0] * len(vocab)
    tokens = _tokenize(text)
    if not tokens:
        return vec
    counts = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    n = len(tokens)
    for term, cnt in counts.items():
        if term in vocab:
            vec[vocab[term]] = (cnt / n) * idf[term]
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec

# ── Likert parser ─────────────────────────────────────────────────────────────

def _parse_likert(val):
    """Extract leading digit from strings like '4 - Agree', clip to [1, 5]."""
    m = re.match(r'^(\d)', str(val))
    v = int(m.group(1)) if m else 3    # default to midpoint if unparseable
    return max(1, min(5, v))

# ── Price parser ──────────────────────────────────────────────────────────────

def _parse_price(val):
    """
    Match the training pipeline exactly: strip $, commas, and whitespace,
    then attempt float conversion. Returns NaN on failure — caller must
    handle NaN by substituting the saved median.
    """
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return float('nan')
    cleaned = re.sub(r'[\$,\s]', '', str(val))
    try:
        return float(cleaned)
    except ValueError:
        return float('nan')

# ── Feature builder for one row ───────────────────────────────────────────────

def _build_features(row):
    """
    Convert a renamed row dict into a flat float list matching the order:
        MODEL_FEATURES  (structured)
        + TF-IDF features for text_feel, text_food, text_soundtrack
    """

    # ── Numeric features ──────────────────────────────────────────────────────

    emotion = float(row.get('emotion_intensity', 5))
    emotion = max(1.0, min(10.0, emotion))

    num_colours = float(row.get('num_colours', 0) or 0)
    num_colours = min(num_colours, _CLIP_CAPS['num_colours'])

    num_objects = float(row.get('num_objects', 0) or 0)
    num_objects = min(num_objects, _CLIP_CAPS['num_objects'])

    # Parse price exactly as training did — NaN → fall back to saved median
    price = _parse_price(row.get('price_raw', float('nan')))
    if math.isnan(price):
        price = math.expm1(_CLIP_CAPS['price_log_median'])  # reverse log1p
    price     = max(0.0, min(price, _CLIP_CAPS['price']))
    price_log = math.log1p(price)

    # ── Likert features ───────────────────────────────────────────────────────

    likert = {
        'likert_sombre':  _parse_likert(row.get('likert_sombre',  3)),
        'likert_content': _parse_likert(row.get('likert_content', 3)),
        'likert_calm':    _parse_likert(row.get('likert_calm',    3)),
        'likert_uneasy':  _parse_likert(row.get('likert_uneasy',  3)),
    }

    # ── One-hot categorical features ──────────────────────────────────────────

    CAT_DISPLAY = {
        'cat_room': [
            ('living_room',           'Living room'),
            ('bedroom',               'Bedroom'),
            ('bathroom',              'Bathroom'),
            ('office',                'Office'),
            ('dining_room',           'Dining room'),
        ],
        'cat_who': [
            ('friends',               'Friends'),
            ('family_members',        'Family members'),
            ('coworkers_classmates',  'Coworkers/Classmates'),
            ('strangers',             'Strangers'),
            ('by_yourself',           'By yourself'),
        ],
        'cat_season': [
            ('spring', 'Spring'),
            ('summer', 'Summer'),
            ('fall',   'Fall'),
            ('winter', 'Winter'),
        ],
    }

    cat_vals = {}
    for col, options in CAT_DISPLAY.items():
        raw_str = str(row.get(col, ''))
        for safe, display in options:
            cat_vals[f'{col}_{safe}'] = 1.0 if display in raw_str else 0.0

    # ── Assemble structured vector in MODEL_FEATURES order ────────────────────

    struct_lookup = {
        'emotion_intensity': emotion,
        'num_colours':       num_colours,
        'num_objects':       num_objects,
        'price_log':         price_log,
        **likert,
        **cat_vals,
    }
    struct_vec = [struct_lookup[f] for f in _MODEL_FEATS]

    # ── TF-IDF features ───────────────────────────────────────────────────────

    tfidf_vec = []
    for col in _TEXT_COLS:
        text       = str(row.get(col, ''))
        vocab      = _TFIDF[col]['vocab']
        idf        = _TFIDF[col]['idf']
        tfidf_vec += _tfidf_row(text, vocab, idf)

    return struct_vec + tfidf_vec

# ── Tree inference ────────────────────────────────────────────────────────────

def _predict_tree(node, x):
    """Traverse a serialised tree dict and return the predicted class int."""
    while 'v' not in node:
        node = node['l'] if x[node['f']] <= node['t'] else node['r']
    return node['v']

# ── Forest inference ──────────────────────────────────────────────────────────

def _predict_one(x):
    """Majority vote across all trees for a single feature vector."""
    votes = [0] * _N_CLASSES
    for tree in _TREES:
        votes[_predict_tree(tree, x)] += 1
    return votes.index(max(votes))

# ── Public API ────────────────────────────────────────────────────────────────

def predict_all(filename):
    """
    Read the CSV at `filename`, build features for each row, run the
    Random Forest, and return a list of painting name strings.
    """
    df_test = pd.read_csv(filename)
    df_test = df_test.rename(columns=_RENAME)

    predictions = []
    for _, row in df_test.iterrows():
        features = _build_features(row)
        label    = _predict_one(features)
        predictions.append(_LABEL_MAP[str(label)])

    return predictions