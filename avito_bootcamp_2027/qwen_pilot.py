"""Run the saved RuBERT checkpoints."""
import logging

import torch
from transformers.utils import logging as transformers_logging

from strong import OUT, ROOT, AutoTokenizer, PriceEncoder, prepare, probabilities, score_encoder


def encoder_scores(name, rows):
    path = ROOT / "work" / name
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    logger = logging.getLogger("transformers.modeling_utils")
    progress_enabled = transformers_logging.is_progress_bar_enabled()

    def keep_load_warning(record):
        report = record.getMessage()
        return "LOAD REPORT" not in report or any(
            status in report for status in ("MISSING", "MISMATCH", "CONVERSION")
        )

    logger.addFilter(keep_load_warning)
    transformers_logging.disable_progress_bar()
    try:
        model = PriceEncoder(path)
    finally:
        logger.removeFilter(keep_load_warning)
        if progress_enabled:
            transformers_logging.enable_progress_bar()
    state = torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=False)
    del state
    cfg = {"batch": 2 if name == "tiny" else 1, "length": 256 if name == "tiny" else 192}
    return probabilities(score_encoder(model, prepare(rows, tokenizer, cfg),
                                       cfg, tokenizer, torch.device("cpu")))
