"""Blend candidate scores and calibrate abstention thresholds."""
from price import NONE, VERTICALS, threshold


def combine(neural, lexical, weight):
    return [{price: (1 - weight)*a.get(price, 0) + weight*b.get(price, 0)
             for price in sorted(a.keys() | b.keys())} for a, b in zip(neural, lexical)]


def calibrate(rows, ranked, strength):
    common, _ = threshold(rows, ranked)
    cuts = {}
    for vertical in VERTICALS:
        indices = [i for i, r in enumerate(rows) if r.vertical == vertical]
        subset = [rows[i] for i in indices]
        local, _ = threshold(subset, [ranked[i] for i in indices])
        positives = sum(r.target != NONE for r in subset)
        weight = strength * positives / (positives + 30)
        cuts[vertical] = common + weight * (local - common)
    return cuts


def decide(rows, ranked, cuts):
    return [p if confidence >= cuts[r.vertical] else NONE
            for r, (p, confidence, _) in zip(rows, ranked)]
