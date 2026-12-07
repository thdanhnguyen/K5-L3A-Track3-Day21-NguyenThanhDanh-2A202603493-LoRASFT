"""Free-track benchmark for Vietnamese Lục Bát continuation.

Usage with Lab 21 steps:
  python steps/1_mask_audit.py --data data/custom/train.jsonl --bench free_lucbat/bench_lucbat.py
  python steps/2_train.py      --data data/custom/train.jsonl --out adapters/lucbat-lora
  python steps/3_compare.py    --adapter adapters/lucbat-lora --data data/custom/train.jsonl --bench free_lucbat/bench_lucbat.py --max-new 64
  python steps/4_export.py     --adapter adapters/lucbat-lora --bench free_lucbat/bench_lucbat.py --limit 30 --max-new 64
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from free_lucbat.lucbat_rules import evaluate_lucbat_continuation

DEV_PATH = Path(__file__).with_name("dev.jsonl")


def load() -> list[dict]:
    if not DEV_PATH.exists():
        raise SystemExit(
            f"Không tìm thấy {DEV_PATH}. Chạy `python free_lucbat/prepare_lucbat.py` trước."
        )
    return [json.loads(line) for line in DEV_PATH.open(encoding="utf-8") if line.strip()]


def score(item: dict, reply) -> float:
    text = reply if isinstance(reply, str) else reply.text
    return float(evaluate_lucbat_continuation(item["prompt_lines"], text)["score"])
