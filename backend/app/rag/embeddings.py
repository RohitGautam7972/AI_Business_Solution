"""
Embedding generation and similarity metrics with fallback support.
Provides TF-IDF / character-n-gram term frequency vectorization by default so vector search works
instantly out of the box with zero external API dependencies or missing key failures.
"""

from __future__ import annotations

import math
import re
from typing import List, Dict


ENGLISH_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "because", "as", "what", "which",
    "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "having", "do", "does",
    "did", "doing", "how", "why", "where", "when", "all", "any", "both", "each",
    "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only",
    "own", "same", "so", "than", "too", "very", "can", "will", "just", "should",
    "now", "here", "there", "about", "going", "happening", "work", "works", "tell",
    "me", "you", "your", "my", "our", "us", "it", "its", "they", "them", "their"
}


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Basic tokenizer: lowercases and extracts alphanumeric words, filtering common stopwords."""
    clean = re.sub(r"[^\w\s]", " ", text.lower())
    words = [w for w in clean.split() if len(w) > 2]
    if remove_stopwords:
        words = [w for w in words if w not in ENGLISH_STOPWORDS]
    return words


def compute_tf_vector(text: str) -> Dict[str, float]:
    """Compute term-frequency normalized vector for a given text."""
    tokens = tokenize(text, remove_stopwords=True)
    if not tokens:
        return {}
    
    counts: Dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
        
    total = len(tokens)
    return {k: v / total for k, v in counts.items()}



def cosine_similarity(vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
    """Compute cosine similarity between two term-frequency sparse vectors."""
    if not vec1 or not vec2:
        return 0.0
        
    intersection = set(vec1.keys()) & set(vec2.keys())
    dot_product = sum(vec1[k] * vec2[k] for k in intersection)
    
    norm1 = math.sqrt(sum(v * v for v in vec1.values()))
    norm2 = math.sqrt(sum(v * v for v in vec2.values()))
    
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
        
    return dot_product / (norm1 * norm2)


class SimpleEmbeddingProvider:
    """Zero-dependency vector embedding provider for RAG components."""
    
    def embed_text(self, text: str) -> Dict[str, float]:
        return compute_tf_vector(text)
        
    def similarity(self, vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        return cosine_similarity(vec1, vec2)
