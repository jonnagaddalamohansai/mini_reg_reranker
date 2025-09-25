import numpy as np
from typing import List, Dict

def normalize_scores(scores: List[float]) -> List[float]:
    """Normalize list of scores to [0, 1]."""
    if not scores:
        return []
    min_s, max_s = min(scores), max(scores)
    if min_s == max_s:
        return [0.5] * len(scores)
    return [(s - min_s) / (max_s - min_s) for s in scores]

def blend_scores(vector_scores: List[float], keyword_scores: List[float], alpha: float = 0.6) -> List[float]:
    """Blend vector + keyword scores with weight alpha."""
    v_norm = normalize_scores(vector_scores)
    k_norm = normalize_scores(keyword_scores)
    return [alpha * v + (1 - alpha) * k for v, k in zip(v_norm, k_norm)]

def save_results_csv(path: str, rows: List[Dict[str, str]]) -> None:
    """Save results as CSV (rows = list of dicts)."""
    import csv
    if not rows: return
    keys = rows[0].keys()
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
