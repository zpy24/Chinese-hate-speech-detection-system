#!/usr/bin/env python3
"""Evaluate quadruple predictions with the official hard/soft matching rules."""
from __future__ import annotations

import argparse
import json
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, List, Tuple

from quadruple_utils import clean_span, load_json, output_from_item


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate quadruple extraction outputs.")
    parser.add_argument("--gold_file", required=True, help="Gold JSON file with output or Q* fields.")
    parser.add_argument(
        "--pred_file",
        required=True,
        help="Prediction txt file, one output line per item, or JSON with response fields.",
    )
    return parser.parse_args()


def split_quads(text: str) -> List[str]:
    text = clean_span(text)
    parts = text.split("[SEP]")
    return [part.replace("[END]", "").strip() for part in parts if part.replace("[END]", "").strip()]


def split_fields(quad: str) -> List[str]:
    return [field.strip() for field in quad.split(" | ")]


def load_predictions(path: Path) -> List[str]:
    if path.suffix.lower() == ".json":
        data = load_json(path)
        if not isinstance(data, list):
            raise ValueError(f"{path} must contain a JSON list.")
        return [clean_span(item.get("response") or item.get("prediction") or output_from_item(item)) for item in data]
    with open(path, "r", encoding="utf-8-sig") as handle:
        return [line.rstrip("\n") for line in handle]


def prf(tp: int, pred_pos: int, gold_pos: int) -> Tuple[float, float, float]:
    precision = tp / pred_pos if pred_pos else 0.0
    recall = tp / gold_pos if gold_pos else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def calculate(gold_outputs: Iterable[str], pred_outputs: Iterable[str], soft: bool) -> Tuple[int, int, int]:
    true_pos = 0
    pred_pos = 0
    gold_pos = 0

    for gold_text, pred_text in zip(gold_outputs, pred_outputs):
        gold_quads = split_quads(gold_text)
        pred_quads = split_quads(pred_text)
        gold_pos += len(gold_quads)
        pred_pos += len(pred_quads)

        unmatched = gold_quads[:]
        for pred in pred_quads:
            pred_fields = split_fields(pred)
            match_index = None
            for idx, gold in enumerate(unmatched):
                if not soft:
                    if pred == gold:
                        match_index = idx
                        break
                    continue

                gold_fields = split_fields(gold)
                if len(gold_fields) != 4 or len(pred_fields) != 4:
                    continue
                target_sim = SequenceMatcher(None, gold_fields[0], pred_fields[0]).ratio()
                argument_sim = SequenceMatcher(None, gold_fields[1], pred_fields[1]).ratio()
                if (
                    target_sim >= 0.5
                    and argument_sim >= 0.5
                    and gold_fields[2] == pred_fields[2]
                    and gold_fields[3] == pred_fields[3]
                ):
                    match_index = idx
                    break

            if match_index is not None:
                true_pos += 1
                unmatched.pop(match_index)

    return true_pos, pred_pos, gold_pos


def main() -> None:
    args = parse_args()
    gold_data = load_json(Path(args.gold_file))
    if not isinstance(gold_data, list):
        raise ValueError(f"{args.gold_file} must contain a JSON list.")
    pred_outputs = load_predictions(Path(args.pred_file))
    gold_outputs = [output_from_item(item) for item in gold_data]

    if len(gold_outputs) != len(pred_outputs):
        raise ValueError(
            f"Gold/prediction length mismatch: {len(gold_outputs)} gold vs {len(pred_outputs)} predictions."
        )

    hard_counts = calculate(gold_outputs, pred_outputs, soft=False)
    soft_counts = calculate(gold_outputs, pred_outputs, soft=True)
    hard_p, hard_r, hard_f1 = prf(*hard_counts)
    soft_p, soft_r, soft_f1 = prf(*soft_counts)
    final_score = (hard_f1 + soft_f1) / 2

    print(f"Hard  P/R/F1: {hard_p:.4f} / {hard_r:.4f} / {hard_f1:.4f}")
    print(f"Soft  P/R/F1: {soft_p:.4f} / {soft_r:.4f} / {soft_f1:.4f}")
    print(f"Final score : {final_score:.4f}")
    print(f"Counts      : hard_tp={hard_counts[0]}, soft_tp={soft_counts[0]}, pred={hard_counts[1]}, gold={hard_counts[2]}")


if __name__ == "__main__":
    main()
