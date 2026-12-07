#!/usr/bin/env python3
"""Prepare clean Vietnamese Lục Bát continuation train/dev splits from `truongpdd/vietnamese_poetry`.

Pipeline:
  1. Load `truongpdd/vietnamese_poetry` (Hugging Face) and filter `the_loai == "luc_bat"`.
  2. Strip the dataset's header line (`thơ lục bát:`) to avoid label/format leakage.
  3. Extract at most ONE 4-line consecutive segment (L1, B1 -> L2, B2) per poem (`group = poem-<idx>`),
     keeping only pairs where BOTH the opening couplet and target couplet strictly satisfy
     Vietnamese lục bát prosody (`free_lucbat/lucbat_rules.py`).
  4. Deduplicate by normalized opening couplet and target couplet.
  5. Split deterministically (`seed=21`) into 60 held-out dev items + 1,000 train items,
     enforcing ZERO exact, near (8-gram >= 0.6), or group overlap via `labkit.custom.overlap`.

Outputs:
  - data/custom/train.jsonl   (1,000 examples, gitignored working dataset)
  - data/custom/dev.jsonl     (60 benchmark items)
  - free_lucbat/dev.jsonl     (same 60 benchmark items, tracked in git for bench_lucbat.py)
  - free_lucbat/prep_stats.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from datasets import load_dataset

from free_lucbat.lucbat_rules import (
    check_bat_tones,
    check_luc_tones,
    evaluate_lucbat_continuation,
    is_valid_vi_word,
    rhymes_match,
    tokenize_line,
)
from labkit import custom

SYSTEM_PROMPT = (
    "Bạn là nhà thơ tiếng Việt chuyên viết thơ lục bát truyền thống.\n"
    "Khi nhận 2 câu thơ lục bát mở đầu (1 câu 6 chữ, 1 câu 8 chữ), hãy viết tiếp đúng 2 câu thơ lục bát "
    "tiếp theo (1 câu 6 chữ, 1 câu 8 chữ) tuân thủ chặt luật lục bát:\n"
    "- Chữ thứ 6 của câu lục viết tiếp hiệp vần với chữ thứ 8 của câu bát mở đầu, và hiệp vần với "
    "chữ thứ 6 của câu bát viết tiếp (không lặp lại nguyên từ).\n"
    "- Luật bằng–trắc: câu lục có chữ 2 bằng, 4 trắc, 6 bằng; câu bát có chữ 2 bằng, 4 trắc, 6 bằng, "
    "8 bằng (chữ 6 và chữ 8 khác thanh ngang/huyền).\n"
    "Chỉ trả về đúng 2 câu thơ viết tiếp trên 2 dòng, không giải thích hay thêm tiêu đề."
)


def make_user_prompt(l1: str, b1: str) -> str:
    return f"Viết tiếp 2 câu thơ lục bát cho 2 câu sau:\n{l1}\n{b1}"


def is_clean_opening(l1: str, b1: str) -> bool:
    w1, w2 = tokenize_line(l1), tokenize_line(b1)
    return (
        len(w1) == 6
        and len(w2) == 8
        and all(is_valid_vi_word(w) for w in w1 + w2)
        and rhymes_match(w1[5], w2[5])
        and check_luc_tones(w1)
        and check_bat_tones(w2)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-dev", type=int, default=60)
    ap.add_argument("--seed", type=int, default=21)
    a = ap.parse_args()

    ds = load_dataset("truongpdd/vietnamese_poetry", split="train")
    total_all = len(ds)
    total_lucbat = 0
    has_4_lines = 0
    valid_prosody = 0

    candidates = []
    seen_prompt = set()
    seen_target = set()

    for idx, rec in enumerate(ds):
        if rec["the_loai"] != "luc_bat":
            continue
        total_lucbat += 1
        raw_lines = rec["text"].split("\n")
        # Strip the dataset's header line ("thơ lục bát:")
        body = raw_lines[1:] if raw_lines and raw_lines[0].strip().lower().startswith("thơ") else raw_lines
        lines = [ln.strip() for ln in body if ln.strip()]
        if len(lines) < 4:
            continue
        has_4_lines += 1

        l1, b1, l2, b2 = lines[0], lines[1], lines[2], lines[3]
        if not is_clean_opening(l1, b1):
            continue
        target = f"{l2}\n{b2}"
        ev = evaluate_lucbat_continuation([l1, b1], target)
        if ev["score"] < 1.0:
            continue
        valid_prosody += 1

        p_key = " ".join(tokenize_line(l1)) + " | " + " ".join(tokenize_line(b1))
        t_key = " ".join(tokenize_line(l2)) + " | " + " ".join(tokenize_line(b2))
        if p_key in seen_prompt or t_key in seen_target:
            continue
        seen_prompt.add(p_key)
        seen_target.add(t_key)

        candidates.append({
            "poem_idx": idx,
            "group": f"poem-{idx:06d}",
            "prompt_lines": [l1, b1],
            "target": target,
            "user": make_user_prompt(l1, b1),
        })

    deduped = len(candidates)
    rng = random.Random(a.seed)
    rng.shuffle(candidates)

    dev_raw = candidates[: a.n_dev]
    pool_raw = candidates[a.n_dev :]

    dev_items = []
    for i, c in enumerate(dev_raw):
        dev_items.append({
            "id": f"lb-dev-{i:04d}",
            "group": c["group"],
            "prompt_lines": c["prompt_lines"],
            "reference": c["target"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": c["user"]},
            ],
        })

    # Filter out any training candidate that has exact/near/group overlap with dev
    dev_shingles = [custom._shingles(custom._user_text(it["messages"])) for it in dev_items]
    dev_exact = {custom.norm(custom._user_text(it["messages"])) for it in dev_items}
    dev_groups = {it["group"] for it in dev_items}

    train_items = []
    dropped_near = 0
    for c in pool_raw:
        if len(train_items) >= a.n_train:
            break
        if c["group"] in dev_groups or custom.norm(c["user"]) in dev_exact:
            dropped_near += 1
            continue
        sh = custom._shingles(c["user"])
        if any(ds_sh and sh and len(sh & ds_sh) / len(ds_sh) >= 0.6 for ds_sh in dev_shingles):
            dropped_near += 1
            continue
        i = len(train_items)
        train_items.append({
            "id": f"lb-train-{i:04d}",
            "group": c["group"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": c["user"]},
                {"role": "assistant", "content": c["target"]},
            ],
        })

    assert len(train_items) == a.n_train, f"only found {len(train_items)} clean train items"
    assert len(dev_items) == a.n_dev, f"only found {len(dev_items)} clean dev items"

    ov = custom.overlap(train_items, dev_items)
    assert ov["exact"] == 0 and ov["near"] == 0 and ov["same_group"] == 0, f"unexpected overlap: {ov}"

    # Verify 100% of dev ground-truth references pass the scorer
    for it in dev_items:
        ev = evaluate_lucbat_continuation(it["prompt_lines"], it["reference"])
        assert ev["score"] == 1.0, f"dev item {it['id']} failed self-check: {ev}"

    out_dir = ROOT / "data" / "custom"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "train.jsonl", "w", encoding="utf-8") as f:
        for r in train_items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for p in (out_dir / "dev.jsonl", ROOT / "free_lucbat" / "dev.jsonl"):
        with open(p, "w", encoding="utf-8") as f:
            for r in dev_items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "source": "truongpdd/vietnamese_poetry",
        "seed": a.seed,
        "total_poems_all_genres": total_all,
        "total_lucbat_poems": total_lucbat,
        "lucbat_with_at_least_4_lines": has_4_lines,
        "passed_strict_prosody_filter": valid_prosody,
        "after_dedup": deduped,
        "dropped_near_dev": dropped_near,
        "n_train": len(train_items),
        "n_dev": len(dev_items),
        "overlap": ov,
    }
    (ROOT / "free_lucbat" / "prep_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"wrote {out_dir / 'train.jsonl'} ({len(train_items)}) and free_lucbat/dev.jsonl ({len(dev_items)})")


if __name__ == "__main__":
    main()
