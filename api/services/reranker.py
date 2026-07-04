"""
Re-ranker: takes the top-K ANN candidates and re-scores them
using the raw cosine similarity (already done by Qdrant) plus
a lightweight aspect-ratio / resolution affinity bonus.

This keeps the service fast while slightly boosting precision
for query images that have a distinctive aspect ratio.
"""

from __future__ import annotations

from typing import List

from qdrant_client.models import ScoredPoint


def rerank(
    hits: List[ScoredPoint],
    query_width: int = 0,
    query_height: int = 0,
    alpha: float = 0.05,
) -> List[ScoredPoint]:
    """
    Re-score ANN hits.

    Score = cosine_sim + alpha * aspect_affinity

    Parameters
    ----------
    hits          : Raw Qdrant results (already sorted by cosine desc)
    query_width   : Query image width  (0 = skip aspect bonus)
    query_height  : Query image height (0 = skip aspect bonus)
    alpha         : Weight for aspect-ratio bonus (keep small: 0.01–0.1)
    """
    if not hits:
        return hits

    q_aspect = (query_width / max(query_height, 1)) if query_height > 0 else None

    scored: list[tuple[float, ScoredPoint]] = []
    for hit in hits:
        base = hit.score
        bonus = 0.0
        if q_aspect is not None and hit.payload:
            w = hit.payload.get("width", 0)
            h = hit.payload.get("height", 1)
            r_aspect = w / max(h, 1)
            diff = abs(q_aspect - r_aspect) / max(q_aspect, r_aspect, 1e-6)
            bonus = alpha * max(0.0, 1.0 - diff)
        scored.append((base + bonus, hit))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [hit for _, hit in scored]
