"""Extract learned price formats and write submission files."""
import csv
import os
from collections import Counter
from itertools import groupby
from pathlib import Path

from candidates import NONE

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("AVITO_DATA_DIR", ROOT / "data"))


def units(text):
    def kind(c):
        if c.isdigit():
            return "#"
        if c.isalpha():
            return "letter"
        return " " if c.isspace() else c

    start = 0
    for category, group in groupby(text, kind):
        word = "".join(group)
        end = start + len(word)
        yield (word.lower() if category == "letter" else category), start, end
        start = end


def formats(rows):
    counts = Counter(tuple(u for u, _, _ in units(row.target)) for row in rows if row.target != NONE)
    prefixes = {pattern[:i] for pattern in counts for i in range(1, len(pattern)+1)}
    return counts, prefixes


def candidates(row, patterns):
    counts, prefixes = patterns
    for turn, (seller, message) in enumerate(row.messages):
        if seller:
            continue
        tokens = list(units(message))
        for i, (_, start, _) in enumerate(tokens):
            pattern = ()
            for j in range(i, len(tokens)):
                token, _, end = tokens[j]
                pattern += (token,)
                if pattern not in prefixes:
                    break
                if pattern in counts:
                    yield turn, start, end, counts[pattern]


def save(rows, prices, path=ROOT / "answer.csv"):
    assert len(rows) == len(prices) == len({r.chat_id for r in rows})
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        for row, price in zip(rows, prices):
            assert price and (price == NONE or any(not side and price in msg for side,msg in row.messages))
            writer.writerow([row.chat_id, price])
    temporary.replace(path)
