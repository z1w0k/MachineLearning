"""Train two pretrained encoders and select by exact macro-F1 on held-out train."""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from full import DATA, ROOT, candidates, formats, save
from price import (NONE, VERTICALS, PriceEncoder, deduplicate, loader, metrics,
                   prepare, read, release, score_encoder, split, threshold, predictions)

OUT = ROOT / "strong_run"


def make_span(row, turn, left, right, count=0):
    text = row.messages[turn][1]
    price = text[left:right]
    attrs = [math.log1p(count)/10, len(price)/20, turn/len(row.messages),
             left/len(text), float(text.strip() == price), float("?" in text),
             float(text[right:right+1].isalpha()), sum(c.isdigit() for c in price)/10,
             float(price[-1].isdigit()), float(" " in price), float("₽" in price),
             min(len(text), 500)/500, 0.]
    return turn, left, right, price, attrs


def add_spans(rows, patterns):
    for row in rows:
        row.spans = [make_span(row, *match) for match in candidates(row, patterns)]


def probabilities(scores):
    """Combine repeated mentions before normalizing over distinct prices and NONE."""
    result = []
    for group in scores:
        maximum = max(score for score, _ in group.values())
        weights = {p: math.exp(score-maximum) for p, (score, _) in group.items()}
        total = sum(weights.values())
        result.append({p: value/total for p, value in weights.items()})
    return result


def picks(groups):
    return [max(((price, prob, 0) for price, prob in g.items() if price != NONE),
                key=lambda x: x[1], default=(NONE, -1, 0)) for g in groups]


def blend(first, second):
    return [{p: (a.get(p, 0) + b.get(p, 0))/2 for p in sorted(a.keys() | b.keys())}
            for a, b in zip(first, second)]


def train_epoch(model, batches, optimizer, device):
    model.train()
    for step, batch in enumerate(batches, 1):
        ids, mask, spans, attrs, valid, gold = [x.to(device) for x in batch]
        optimizer.zero_grad(set_to_none=True)
        scores = model(ids, mask, spans, attrs, valid)
        # Any occurrence of the correct string is acceptable.
        loss = scores.logsumexp(1) - scores.masked_fill(~gold, -1e4).logsumexp(1)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        if step % 500 == 0:
            print(f"  {step}/{len(batches)} steps", flush=True)


def fit(name, train, tune, evaluation, device):
    path = ROOT / "work" / name
    tiny = name == "tiny"
    cfg = {"batch": 2 if tiny else 1, "length": 256 if tiny else 192}
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    model = PriceEncoder(path)
    # Adam would allocate two full-size state tensors for the vocabulary table.
    model.bert.embeddings.requires_grad_(False)
    if not tiny:
        for layer in model.bert.encoder.layer[:9]:
            layer.requires_grad_(False)
    model.to(device)
    trainable = [p for p in model.bert.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": trainable, "lr": 3e-5 if tiny else 1.5e-5},
        {"params": model.score.parameters(), "lr": 3e-4}
    ], foreach=False)
    samples = [s for s in prepare(train, tokenizer, cfg) if any(s.gold) and len(s.texts)>1]
    batches = loader(samples, cfg, tokenizer, shuffle=True)
    held = prepare(tune, tokenizer, cfg)
    best = -1
    checkpoint = OUT / (name + ".pt")
    for epoch in range(1, 5 if tiny else 4):
        train_epoch(model, batches, optimizer, device)
        probs = probabilities(score_encoder(model, held, cfg, tokenizer, device))
        _, score = threshold(tune, picks(probs))
        print(f"{name} epoch {epoch}, tune F1 {score:.5f}", flush=True)
        if score > best:
            best = score
            torch.save({k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad},
                       checkpoint)
        else:
            break
    del optimizer
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=False)
    return probabilities(score_encoder(model, held + prepare(evaluation, tokenizer, cfg),
                                       cfg, tokenizer, device))


def run(device_name):
    torch.manual_seed(42)
    device = torch.device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(4)
    print("Device:", device, flush=True)
    raw = read(DATA, "train")
    groups = {r.group for r in raw}
    rows = deduplicate(raw)
    fit_ids, tune_ids = next(split(rows, 5, 1729))
    train, tune = ([rows[i] for i in ids] for ids in (fit_ids, tune_ids))
    val = [r for r in read(DATA, "val") if r.group not in groups]
    test = read(DATA, "test")
    add_spans(train + tune + val + test, formats(train))
    for v in VERTICALS:
        gold = [r for r in val if r.vertical == v and r.target != NONE]
        print(v, "coverage", sum(any(s[3] == r.target for s in r.spans) for r in gold), "/", len(gold))
    best = -1
    variants = {}
    report = {}
    for name in ("tiny", "base", "ensemble"):
        if name == "ensemble":
            probs = blend(variants["tiny"], variants["base"])
        else:
            probs = fit(name, train, tune, val+test, device)
            release(device)
            variants[name] = probs
        ranked = picks(probs)
        cut, score = threshold(tune, ranked[:len(tune)])
        answers = predictions(ranked[len(tune):], cut)
        report[name] = {"tune": score, "threshold": cut, "val": metrics(val, answers[:len(val)])}
        print(name, report[name], flush=True)
        if score > best:
            save(test, answers[len(val):], OUT / "answer.csv")
            report["selected"] = name
            best = score
        temp = OUT / "metrics.tmp"
        temp.write_text(json.dumps(report, indent=2))
        temp.replace(OUT / "metrics.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run(args.device)
    else:
        OUT.mkdir(exist_ok=True)
        try:
            subprocess.run([sys.executable, "-u", __file__, "--worker", "--device", args.device], timeout=9.75*3600, check=True)
        except subprocess.TimeoutExpired:
            print("Time limit reached. See strong_run for completed stages.")
