"""Small text utilities shared by the retriever, the semantic evaluator and the offline judge."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .config import SETTINGS

NEGATION = re.compile(r"\b(not|no|cannot|can't|never|won't|isn't|aren't|nor)\b", re.I)
NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [p.strip() for p in parts if p.strip() and not p.strip().startswith("#")]


def is_negative(sentence: str) -> bool:
    return bool(NEGATION.search(sentence))


def numbers(sentence: str) -> set[str]:
    return set(NUMBER.findall(sentence))


def load_policies(policies_dir: Path = SETTINGS.policies_dir) -> dict[str, list[str]]:
    """Return {doc_id: [sentences]} where doc_id looks like 'policy/bereavement'."""
    docs = {}
    for path in sorted(policies_dir.glob("*.md")):
        docs[f"policy/{path.stem}"] = split_sentences(path.read_text())
    return docs


_stemmer = PorterStemmer()
# Standard stop words, minus words that change a policy's meaning ("before" vs "after").
STOP_WORDS = ENGLISH_STOP_WORDS - {"before", "after", "first", "only", "more", "less",
                                    "each", "full", "free", "under", "longer"}


def _tokens(text: str) -> list[str]:
    """Lowercase, drop stop words, stem: 'fares' and 'fare' must match."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_stemmer.stem(w) for w in words if w not in STOP_WORDS]


@lru_cache(maxsize=1)
def vectorizer() -> TfidfVectorizer:
    """TF-IDF model fit on the policy corpus. Stands in for an embedding model offline."""
    corpus = [s for sents in load_policies().values() for s in sents]
    vec = TfidfVectorizer(tokenizer=_tokens, token_pattern=None, lowercase=False,
                          ngram_range=(1, 2), sublinear_tf=True)
    vec.fit(corpus)
    return vec


def cosine(a: str, b: str) -> float:
    m = vectorizer().transform([a, b])
    denom = (np.sqrt(m[0].multiply(m[0]).sum()) * np.sqrt(m[1].multiply(m[1]).sum())) or 1.0
    return float(m[0].multiply(m[1]).sum() / denom)
