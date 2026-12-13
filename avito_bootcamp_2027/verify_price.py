"""Verify individual purchase offers and blend with the saved dialogue ranker."""
import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from full import save
from hybrid import calibrate, combine, decide
from qwen_pilot import encoder_scores
from strong import DATA, ROOT, NONE, add_spans, blend, deduplicate, formats, metrics, picks, read, split

MODELS = ROOT / "work"
CATEGORIES = dict(Goods="Товары", Realty="Недвижимость", Services="Услуги", Transport="Транспорт")


def data(smoke):
    raw = read(DATA, "train")
    known = {r.group for r in raw}
    rows = deduplicate(raw)
    fit, hold = next(split(rows, 5, 1729))  # same split as both saved encoders
    train, tune = ([rows[i] for i in indices] for indices in (fit, hold))
    val = [r for r in read(DATA, "val") if r.group not in known]
    test = read(DATA, "test")
    if smoke:
        train, tune, val, test = train[:100], tune[:80], val[:30], test[:10]
    add_spans(train + tune + val + test, formats(train))
    return train, tune, val, test


def examples(rows, tokenizer, shortlist=None, training=False):
    """Mark the exact quote and keep the dialogue around it, even in a long chat."""
    result = []
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False, verbose=False)
    for i, row in enumerate(rows):
        if not row.spans:
            continue
        if training and row.target != NONE and not any(s[3] == row.target for s in row.spans):
            continue
        parts = [("Продавец: " if seller else "Покупатель: ") + text
                 for seller, text in row.messages]
        for turn, left, right, price, _ in row.spans:
            if shortlist is not None and price not in shortlist[i]:
                continue
            before = "\n".join(parts[:turn] + ["Покупатель: " + row.messages[turn][1][:left]])
            after = "\n".join([row.messages[turn][1][right:]] + parts[turn+1:])
            prefix = encode(CATEGORIES[row.vertical] + ". Цена покупателя: " + price)[:24]
            quote = encode(price)[:20]
            left_ids, right_ids = encode(before[-450:]), encode(after[:450])
            room = 144 - len(prefix) - len(quote) - 5
            keep = min(len(left_ids), max(room // 2, room - len(right_ids)))
            ids = [tokenizer.cls_token_id, *prefix, tokenizer.sep_token_id]
            header = len(ids)
            ids.extend(left_ids[len(left_ids)-keep:])
            marker = len(ids)
            ids.extend([tokenizer.mask_token_id, *quote, tokenizer.mask_token_id])
            ids.extend(right_ids[:room-keep])
            ids.append(tokenizer.sep_token_id)
            result.append((i, price, torch.tensor(ids), header, marker, float(row.target == price)))
    return result


def pack(batch):
    _, _, tokens, headers, markers, labels = zip(*batch)
    ids = pad_sequence(tokens, batch_first=True, padding_value=0)
    segment = torch.arange(ids.size(1))[None, :] >= torch.tensor(headers)[:, None]
    return ids, segment.long(), torch.tensor(markers), torch.tensor(labels)


class Verifier(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODELS / name)
        self.encoder.embeddings.requires_grad_(False)
        if name == "base":
            for layer in self.encoder.encoder.layer[:8]:
                layer.requires_grad_(False)
        width = self.encoder.config.hidden_size
        self.classifier = nn.Sequential(nn.Dropout(.15), nn.Linear(2 * width, 1))

    def forward(self, ids, segments, markers):
        hidden = self.encoder(input_ids=ids, attention_mask=ids.ne(0),
                              token_type_ids=segments).last_hidden_state
        quote = hidden[torch.arange(len(ids)), markers]
        return self.classifier(torch.cat([hidden[:, 0], quote], dim=1)).flatten()


@torch.inference_mode()
def predict(model, items, count, batch_size):
    model.eval()
    scores = [{} for _ in range(count)]
    items = sorted(items, key=lambda x: len(x[2]))
    for start in range(0, len(items), batch_size):
        batch = items[start:start+batch_size]
        ids, segments, markers, _ = pack(batch)
        probs = model(ids, segments, markers).sigmoid().tolist()
        for (i, price, *_), prob in zip(batch, probs):
            scores[i][price] = max(scores[i].get(price, 0), prob)
    return scores


def sample(items, epoch):
    """Keep true offers and sample up to two negatives per chat per epoch."""
    rng = random.Random(100 + epoch)
    negatives, selected = {}, []
    for item in items:
        if item[-1]:
            selected.append(item)
        else:
            negatives.setdefault(item[0], []).append(item)
    for group in negatives.values():
        selected.extend(rng.sample(group, min(2, len(group))))
    rng.shuffle(selected)
    return selected


def train_verifier(name, train, evaluation, prior, smoke):
    tiny = name == "tiny"
    batch_size = 8 if tiny else 3
    tokenizer = AutoTokenizer.from_pretrained(MODELS / name)
    model = Verifier(name)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 3e-5 if tiny else 1.5e-5},
        {"params": model.classifier.parameters(), "lr": 2e-4}
    ], foreach=False)
    train_items = examples(train, tokenizer, training=True)
    top = [sorted((p for p in g if p != NONE), key=g.get, reverse=True)[:3] for g in prior]
    eval_items = examples(evaluation, tokenizer, top)
    print(f"{name}: {len(train_items)} training quotes, {len(eval_items)} to verify", flush=True)
    for epoch in range(1 if smoke else 2):
        model.train()
        batches = DataLoader(sample(train_items, epoch), batch_size=batch_size, collate_fn=pack)
        start = time.monotonic()
        for step, (ids, segments, markers, labels) in enumerate(batches, 1):
            optimizer.zero_grad(set_to_none=True)
            logits = model(ids, segments, markers)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step == 100 or step % 500 == 0:
                minutes = (time.monotonic() - start) / step * (len(batches)-step) / 60
                print(f"{name} epoch {epoch+1}: {step}/{len(batches)}, ~{minutes:.0f} min left in epoch", flush=True)
    return predict(model, eval_items, len(evaluation), batch_size)


def cached(path, compute):
    if path.exists():
        print("Using", path.name, flush=True)
        return json.loads(path.read_text())
    values = compute()
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(values, ensure_ascii=False))
    temp.replace(path)
    return values


def run(smoke):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    train, tune, val, test = data(smoke)
    rows = tune + val + test
    n, m = len(tune), len(tune) + len(val)
    out = ROOT / ("verify_smoke" if smoke else "verify_run")
    out.mkdir(exist_ok=True)
    digest = hashlib.sha256()
    for path in [Path(__file__), *sorted(DATA.glob("*.csv")), ROOT/"strong_run/tiny.pt", ROOT/"strong_run/base.pt"]:
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    cache = out / digest.hexdigest()[:16]
    cache.mkdir(exist_ok=True)
    print("Loading previous ensemble", flush=True)
    prior = cached(cache/"prior.json", lambda: blend(encoder_scores("tiny", rows), encoder_scores("base", rows)))
    best, report = -1, {}
    for name in ("baseline", "tiny", "base", "both"):
        if name == "baseline":
            scores = prior
        elif name == "both":
            scores = combine(tiny, scores, .5)
        else:
            torch.manual_seed(42)
            scores = cached(cache/f"{name}.json", lambda: train_verifier(name, train, rows, prior, smoke))
            if name == "tiny":
                tiny = scores
        settings = []
        for weight in ([0.] if name == "baseline" else [.25, .5, .75]):
            ranked = picks(combine(prior, scores, weight))
            for strength in (0., .5):
                cuts = calibrate(tune, ranked[:n], strength)
                quality = metrics(tune, decide(tune, ranked[:n], cuts))["macro"]
                settings.append((quality, weight, cuts, ranked))
        quality, weight, cuts, ranked = max(settings, key=lambda item: item[0])
        report[name] = dict(tune=quality, weight=weight, thresholds=cuts,
                            val=metrics(val, decide(val, ranked[n:m], cuts)))
        if quality > best:
            best = quality
            report["selected"] = name
            save(test, decide(test, ranked[m:], cuts), out/"answer.csv")
        print(name, report[name], "selected:", report["selected"], flush=True)
        temp = out / "metrics.tmp"
        temp.write_text(json.dumps(report, indent=2))
        temp.replace(out/"metrics.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker or args.smoke:
        run(args.smoke)
    else:
        try:
            subprocess.run([sys.executable, "-u", __file__, "--worker"], timeout=6*3600, check=True)
        except subprocess.TimeoutExpired:
            print("Six-hour limit reached. See verify_run for completed stages.")
