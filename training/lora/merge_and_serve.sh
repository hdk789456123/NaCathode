#!/usr/bin/env bash
# Optional deployment of a trained text-only excerpt adapter. It cannot accept PDF images.
set -euo pipefail
ADAPTER="${1:-training/lora/output/nacathode_text_v1}"
MERGED="${2:-training/lora/merged/nacathode_text_v1}"
llamafactory-cli export --model_name_or_path Qwen/Qwen3-4B --adapter_name_or_path "$ADAPTER" \
  --template qwen3 --finetuning_type lora --export_dir "$MERGED" --export_size 4
python -m vllm.entrypoints.openai.api_server --model "$MERGED" --served-model-name nacathode-extractor-4b \
  --host 127.0.0.1 --port 8001 --max-model-len 8192
