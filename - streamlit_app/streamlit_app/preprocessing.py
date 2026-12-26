"""Arabic text preprocessing for the Arabic News project.

from preprocessing import preprocess
preprocess(text, mode="light")   # transformers, sentence embeddings, summarization
preprocess(text, mode="heavy")   # TF-IDF, BM25, classic ML
Apply the SAME mode to documents and to the user's query.
"""
import re
import unicodedata
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem.isri import ISRIStemmer

try:
    stopwords.words("arabic")
except LookupError:
    try:
        nltk.download("stopwords", quiet=True)
    except Exception:
        pass

# Heavy mode settings
HEAVY_STOPWORDS = True
HEAVY_REDUCE = None          # None | "stem" | "lemma"

URL = re.compile(r"(?:https?://|www\.)[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+")
INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dcـ]")   # includes tatweel
# Punctuation and symbols, keeping % and separators inside numbers
SYMBOLS = re.compile(r"(?!(?<=\d)[.,،](?=\d))(?:[^\w\s%]|_)")
BROKEN_NUMBER = re.compile(r"\d+(?: \.\d+(?:[،,]\d{3})*)+")


def fix_decimals(text):
    """SANAD only: '82 .1547' -> '1547.82', '670 .1،548' -> '1،548.670'."""
    return BROKEN_NUMBER.sub(lambda m: ".".join(reversed(m.group().split(" ."))), text)


def clean_light(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = URL.sub(" ", text)
    text = INVISIBLE.sub("", text)
    text = DIACRITICS.sub("", text)
    return " ".join(text.split())


def normalize_letters(text):
    text = re.sub("[إأآٱ]", "ا", text)
    return text.replace("ى", "ي").replace("ة", "ه")


def tokenize(text):
    return SYMBOLS.sub(" ", text).split()


# Keep negation words: removing them flips the meaning
NEGATIONS = {"لا", "لم", "لن", "ما", "ليس", "ليست", "غير"}
try:
    _arabic_stopwords = stopwords.words("arabic")
except LookupError:
    _arabic_stopwords = []
STOPWORDS = ({normalize_letters(clean_light(w)) for w in _arabic_stopwords}
             - {normalize_letters(w) for w in NEGATIONS})

_stemmer = ISRIStemmer()


@lru_cache(maxsize=None)
def stem(word):
    return _stemmer.stem(word)


@lru_cache(maxsize=None)
def lemmatize(word):
    # Fallback lemmatizer using stemmer as camel-tools has dependency issue on Python 3.13
    try:
        # Ensure we catch any JSONDecodeError or other import/init errors from CAMeL tools
        from camel_tools.disambig.mle import MLEDisambiguator
        global _mle
        if '_mle' not in globals() or _mle is None:
            _mle = MLEDisambiguator.pretrained()
        analyses = _mle.disambiguate([word])[0].analyses
        if not analyses:
            return word
        lemma = DIACRITICS.sub("", analyses[0].analysis.get("lex", word))
        return re.sub(r"[_\-]\d+$", "", lemma) or word
    except Exception:
        return stem(word) # Safe fallback to stemmer


def preprocess(text, mode="heavy", remove_stopwords=None, reduce="default"):
    text = clean_light(text)
    if mode == "light":
        return text
    if mode != "heavy":
        raise ValueError("mode must be 'light' or 'heavy'")
    remove_stopwords = HEAVY_STOPWORDS if remove_stopwords is None else remove_stopwords
    reduce = HEAVY_REDUCE if reduce == "default" else reduce

    tokens = tokenize(text)
    if remove_stopwords:
        tokens = [t for t in tokens if normalize_letters(t) not in STOPWORDS]
    # Stem / lemmatize before letter normalization so the analyzer reads the word correctly
    if reduce == "stem":
        tokens = [stem(t) for t in tokens]
    elif reduce == "lemma":
        tokens = [lemmatize(t) for t in tokens]
    elif reduce is not None:
        raise ValueError("reduce must be None, 'stem' or 'lemma'")
    return normalize_letters(" ".join(tokens))