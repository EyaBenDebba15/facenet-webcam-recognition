"""Decide who a face belongs to by comparing embeddings."""
import numpy as np

SIMILARITY_THRESHOLD = 0.6  # a reference photo matches above this cosine similarity
MATCH_RATIO = 0.7           # share of a person's photos that must match


def cosine_similarity(embedding, references):
    norms = np.linalg.norm(references, axis=1) * np.linalg.norm(embedding)
    return references @ embedding / norms


def match_ratios(embedding, references, labels):
    """For each person, the share of their reference photos that match the face."""
    matches = cosine_similarity(embedding, references) > SIMILARITY_THRESHOLD
    return {str(name): float(matches[labels == name].mean()) for name in np.unique(labels)}


def identify(embedding, references, labels):
    """Return (name, ratio), or ("Unknown", ratio) if nobody matches well enough."""
    ratios = match_ratios(embedding, references, labels)
    name = max(ratios, key=ratios.get)
    return (name if ratios[name] > MATCH_RATIO else "Unknown"), ratios[name]
