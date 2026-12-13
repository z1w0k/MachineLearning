"""Read dialogs, score price spans with RuBERT and compute macro-F1."""
from bisect import bisect_left, bisect_right
import csv
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path.cwd() / "work" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel

from candidates import FEATURES, NONE

VERTICALS = ("Goods", "Transport", "Realty", "Services")


@dataclass
class Chat:
    chat_id: str
    vertical: str
    messages: tuple
    target: str | None
    spans: list | None = None

    @property
    def group(self):
        return tuple((side, " ".join(text.lower().split())) for side, text in self.messages)


def read(data, split):
    with (data / f"{split}.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [Chat(r["chat_id"], r["vertical"],
                     tuple((m["side"], m["text"] or "") for m in json.loads(r["payload"])),
                     r.get("target")) for r in csv.DictReader(f)]
    if not rows or any(not r.chat_id for r in rows):
        raise ValueError(f"{split}.csv is empty or contains an empty chat ID")
    if any(r.vertical not in VERTICALS or (split != "test" and not r.target) for r in rows):
        raise ValueError(f"Unexpected vertical or missing target in {split}.csv")
    return rows


@dataclass
class Sample:
    tokens: list
    spans: list
    texts: list
    features: list
    gold: list


def tokenize(chat, tokenizer, length):
    titles = dict(zip(VERTICALS, ("Товары", "Транспорт", "Недвижимость", "Услуги")))
    header = tokenizer.encode(titles[chat.vertical] + ":", add_special_tokens=False)
    role = {False: "Покупатель: ", True: "Продавец: "}
    texts = [role[side] + text for side, text in chat.messages]
    encoded = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True, verbose=False) if texts else {}
    ids, positions = [], []
    for side, tokens, offsets in zip(
        (side for side, _ in chat.messages), encoded.get("input_ids", []), encoded.get("offset_mapping", [])
    ):
        shift = len(role[side])
        positions.append((len(ids), [a - shift for a, _ in offsets], [b - shift for _, b in offsets]))
        ids.extend(tokens)
        ids.append(tokenizer.sep_token_id)

    room = length - len(header) - 2
    windows, chosen, prices, features = {}, [], [NONE], [[0.0] * (len(FEATURES) - 1) + [1.0]]

    def window(start):
        if start not in windows:
            windows[start] = len(windows)
            token_windows.append([tokenizer.cls_token_id, *header, *ids[start:start + room], tokenizer.sep_token_id])
        return windows[start]

    token_windows = []
    chosen.append((window(0), 0, 0))
    for message, begin, end, price, attrs in chat.spans:
        base, left, right = positions[message]
        a, b = base + bisect_right(right, begin), base + bisect_left(left, end) - 1
        if b < a or b - a >= room:
            continue
        if b < room and (len(ids) <= room or b < 3 * room // 4):
            start = 0
        else:
            stride = max(1, room // 4)
            middle = max(0, (a + b - room) // 2)
            start = min(a, max(b - room + 1, (middle // stride) * stride))
            start = max(0, min(start, len(ids) - room))
        shift = 1 + len(header) - start
        chosen.append((window(start), a + shift, b + shift))
        prices.append(price)
        features.append(attrs)
    return Sample(token_windows, chosen, prices, features, [p == chat.target for p in prices])


def collate(items, pad):
    tokens = [tokens for item in items for tokens in item.tokens]
    width = max(map(len, tokens))
    count = max(len(item.spans) for item in items)
    ids = torch.tensor([t + [pad] * (width - len(t)) for t in tokens])
    mask = torch.tensor([[1] * len(t) + [0] * (width - len(t)) for t in tokens])
    spans, attrs, valid, gold = [], [], [], []
    offset = 0
    for item in items:
        missing = count - len(item.spans)
        spans.append([(j + offset, a, b) for j, a, b in item.spans] + [(0, 0, 0)] * missing)
        attrs.append(item.features + [[0.0] * len(FEATURES)] * missing)
        valid.append([True] * len(item.spans) + [False] * missing)
        gold.append(item.gold + [False] * missing)
        offset += len(item.tokens)
    return ids, mask, torch.tensor(spans), torch.tensor(attrs), torch.tensor(valid), torch.tensor(gold)


class PriceEncoder(nn.Module):
    def __init__(self, backbone, pretrained=True):
        super().__init__()
        self.bert = (AutoModel.from_pretrained(backbone) if pretrained
                     else AutoModel.from_config(AutoConfig.from_pretrained(backbone)))
        width = self.bert.config.hidden_size
        self.score = nn.Sequential(nn.Linear(width * 3 + len(FEATURES), 128), nn.GELU(),
                                   nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, ids, mask, spans, attrs, valid):
        hidden = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        window, start, end = spans.unbind(dim=-1)
        vectors = torch.cat((hidden[window, start], hidden[window, end], hidden[window, 0], attrs), dim=-1)
        return self.score(vectors).squeeze(-1).masked_fill(~valid, -1e4)


def loader(samples, cfg, tokenizer, shuffle=False):
    return DataLoader(samples, batch_size=cfg["batch"], shuffle=shuffle,
                      collate_fn=lambda items: collate(items, tokenizer.pad_token_id))


@torch.inference_mode()
def score_encoder(model, samples, cfg, tokenizer, device):
    model.eval()
    result = []
    sample_iter = iter(samples)
    for batch in loader(samples, cfg, tokenizer):
        logits = model(*[t.to(device) for t in batch[:-1]]).cpu().numpy()
        for values, item in zip(logits, sample_iter):
            grouped = {}
            for price, attrs, value in zip(item.texts, item.features, values):
                value = float(value)
                if price not in grouped or value > grouped[price][0]:
                    grouped[price] = (value, attrs)
            no_price = grouped[NONE][0]
            result.append({p: (v - no_price, f) for p, (v, f) in grouped.items()})
    return result


def release(device):
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def threshold(rows, picks):
    """Sweep common thresholds and optimize the official macro-F1."""
    true = np.array([sum(r.vertical == v and r.target != NONE for r in rows) for v in VERTICALS])
    predicted, correct = np.zeros(4), np.zeros(4)
    ordered = sorted(
        ((margin, VERTICALS.index(row.vertical), price == row.target)
         for row, (price, margin, _) in zip(rows, picks) if price != NONE), reverse=True
    )
    best, cut = 0.0, ordered[0][0] + 1 if ordered else 0.0
    for i, (margin, v, hit) in enumerate(ordered):
        predicted[v] += 1
        correct[v] += int(hit)
        if i + 1 < len(ordered) and ordered[i + 1][0] == margin:
            continue
        current = float(np.mean(2 * correct / np.maximum(predicted + true, 1)))
        if current > best:
            best = current
            cut = (margin + ordered[i + 1][0]) / 2 if i + 1 < len(ordered) else margin
    return cut, best


def predictions(picks, cut):
    return [price if score >= cut else NONE for price, score, _ in picks]


def metrics(rows, prices):
    result = {}
    for v in VERTICALS:
        pairs = [(r.target, p) for r, p in zip(rows, prices) if r.vertical == v]
        t = sum(g != NONE for g, _ in pairs)
        p = sum(price != NONE for _, price in pairs)
        correct = sum(g == price != NONE for g, price in pairs)
        result[v] = round(2 * correct / (t + p), 6) if t + p else 0.0
    result["macro"] = round(sum(result.values()) / 4, 6)
    return result


def prepare(rows, tokenizer, cfg):
    return [tokenize(r, tokenizer, cfg["length"]) for r in rows]


def split(rows, folds, seed):
    strata = [f"{r.vertical}:{r.target != NONE}" for r in rows]
    groups = [hashlib.sha256(repr(r.group).encode()).hexdigest() for r in rows]
    return StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(rows, strata, groups)


def deduplicate(rows):
    unique, conflicts = {}, set()
    for row in rows:
        previous = unique.setdefault(row.chat_id, row)
        if row != previous:
            conflicts.add(row.chat_id)
    clean = [row for key, row in unique.items() if key not in conflicts]
    print(f"Train: {len(rows) - len(clean)} duplicate rows removed, "
          f"including {len(conflicts)} IDs with conflicting data", flush=True)
    return clean
