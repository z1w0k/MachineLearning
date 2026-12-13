"""Load Qwen locally and verify literal buyer quotes."""
import os
from pathlib import Path

NONE = "NONE"
QWEN = os.getenv("MLX_MODEL", "mlx-community/Qwen3-4B-Instruct-2507-4bit")
TYPES = ["offer", "budget", "accepted", "discount", "delivery", "trade", "other"]
FEATURES = [*TYPES, "best", "turn", "position", "length", "digits", "is_none"]


def load_qwen(model_id):
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    print(f"MLX-LM: {model_id}", flush=True)
    from huggingface_hub import try_to_load_from_cache

    if not Path(model_id).is_dir():
        project_cache = Path(__file__).parent / "work" / "hf" / "hub"
        for cache in (project_cache, None):
            weights = try_to_load_from_cache(model_id, "model.safetensors", cache_dir=cache)
            if isinstance(weights, str):
                folder = Path(weights).parent
                required = ("config.json", "tokenizer.json", "tokenizer_config.json")
                if all((folder / name).is_file() for name in required):
                    model_id = str(folder)
                    break
    model, tokenizer = load(model_id)
    sampler = make_sampler(temp=0.0)

    def complete(prompt, limit):
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
            return_dict=False, enable_thinking=False
        )
        return generate(model, tokenizer, prompt=tokens, max_tokens=limit,
                        sampler=sampler, verbose=False).strip()

    return complete


def verify(items, messages):
    found = {}
    for item in items:
        i, quote = item["i"], item["text"].strip()
        if not 0 <= i < len(messages) or messages[i][0] or not quote or quote == NONE:
            continue
        text = messages[i][1]
        start = text.find(quote)
        while start >= 0:
            end = start + len(quote)
            partial = (start > 0 and text[start-1].isdigit() and quote[0].isdigit()
                       or end < len(text) and text[end].isdigit() and quote[-1].isdigit())
            if not partial:
                attrs = [float(item["kind"] == kind) for kind in TYPES]
                attrs.extend([float(item["best"]), i / max(len(messages)-1, 1),
                              start / len(text), len(quote) / 30,
                              sum(c.isdigit() for c in quote) / 10, 0.0])
                found[i, start, end] = (i, start, end, quote, attrs)
            start = text.find(quote, end)
    return list(found.values())
