#!/bin/bash
set -eu
cd "$(dirname "$0")"

for file in train val test; do
    if [ ! -s "data/$file.csv" ]; then
        echo "Не найден или пуст файл data/$file.csv" >&2
        exit 1
    fi
done

python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/hf download cointegrated/rubert-tiny2 --revision e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae --local-dir work/tiny
.venv/bin/hf download DeepPavlov/rubert-base-cased config.json pytorch_model.bin special_tokens_map.json tokenizer_config.json vocab.txt --revision 4036cab694767a299f2b9e6492909664d9414229 --local-dir work/base
.venv/bin/hf download mlx-community/Qwen3-4B-Instruct-2507-4bit --revision 50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b --local-dir work/qwen

.venv/bin/python -u strong.py --device cpu
.venv/bin/python -u verify_price.py
MLX_MODEL=work/qwen .venv/bin/python -u main.py
