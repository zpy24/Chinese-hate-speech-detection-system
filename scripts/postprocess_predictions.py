#!/usr/bin/env python3
"""Post-process model predictions for the official quadruple metric.

The metric requires exact Targeted Group and Hateful strings, and exact full
quadruple strings for hard matching. This script repairs format, preserves the
most common multi-group order from labeled data, snaps generated spans back to
the source comment, and removes exact duplicate quadruples.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from quadruple_utils import (
    GROUP_RANK,
    Quadruple,
    clean_span,
    content_from_item,
    format_output,
    load_json,
    normalize_groups,
    output_from_item,
    parse_output_text,
    snap_span_to_content,
)


GroupKey = Tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repair and calibrate prediction files.")
    parser.add_argument("--pred_file", required=True, help="Raw or repaired prediction txt file.")
    parser.add_argument("--test_file", required=True, help="Test JSON file with content/input fields.")
    parser.add_argument("--output_file", required=True, help="Post-processed output txt file.")
    parser.add_argument(
        "--group_reference_file",
        action="append",
        default=[],
        help="Labeled JSON file used to learn common multi-group label order. Can be repeated.",
    )
    parser.add_argument("--no_snap_spans", action="store_true", help="Disable snapping target/argument to source substrings.")
    parser.add_argument("--no_dedupe", action="store_true", help="Disable exact duplicate removal.")
    return parser.parse_args()


def group_key(groups: Sequence[str]) -> GroupKey:
    return tuple(sorted(set(groups), key=lambda label: GROUP_RANK.get(label, 999)))


def build_group_order_map(paths: Iterable[str]) -> Dict[GroupKey, List[str]]:
    counts: dict[GroupKey, Counter[Tuple[str, ...]]] = defaultdict(Counter)
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            print(f"Warning: group reference file not found, skipped: {path}")
            continue
        data = load_json(path)
        if not isinstance(data, list):
            continue
        for item in data:
            for raw_quad in output_from_item(item).split("[SEP]"):
                raw_quad = raw_quad.replace("[END]", "").strip()
                fields = [field.strip() for field in raw_quad.split("|")]
                if len(fields) != 4:
                    continue
                hateful = clean_span(fields[3])
                groups, _ = normalize_groups(fields[2], hateful)
                if hateful != "hate" or len(groups) <= 1:
                    continue
                counts[group_key(groups)][tuple(groups)] += 1

    order_map: Dict[GroupKey, List[str]] = {}
    for key, counter in counts.items():
        order_map[key] = list(counter.most_common(1)[0][0])
    return order_map


def dedupe_quads(quads: Sequence[Quadruple]) -> List[Quadruple]:
    result: List[Quadruple] = []
    seen = set()
    for quad in quads:
        key = (quad.target, quad.argument, quad.group_text, quad.hateful)
        if key in seen:
            continue
        seen.add(key)
        result.append(quad)
    return result


def repair_line(line: str, content: str, group_order_map: Dict[GroupKey, List[str]], snap_spans: bool, dedupe: bool) -> str:
    quads, _ = parse_output_text(line)
    repaired: List[Quadruple] = []
    for quad in quads:
        target = snap_span_to_content(quad.target, content) if snap_spans else quad.target
        argument = snap_span_to_content(quad.argument, content) if snap_spans else quad.argument
        groups = quad.groups
        if quad.hateful == "hate" and len(groups) > 1:
            groups = group_order_map.get(group_key(groups), groups)
        repaired.append(Quadruple(target=target, argument=argument, groups=list(groups), hateful=quad.hateful))

    if dedupe:
        repaired = dedupe_quads(repaired)
    if not repaired:
        span = clean_span(content)[:64] or "NULL"
        repaired = [Quadruple(target=span, argument=span, groups=["non-hate"], hateful="non-hate")]
    return format_output(repaired)


def main() -> None:
    args = parse_args()
    test_data = load_json(Path(args.test_file))
    if not isinstance(test_data, list):
        raise ValueError(f"{args.test_file} must contain a JSON list.")

    with open(args.pred_file, "r", encoding="utf-8-sig") as handle:
        pred_lines = [line.rstrip("\n") for line in handle]
    if len(pred_lines) != len(test_data):
        raise ValueError(f"Prediction/test length mismatch: {len(pred_lines)} vs {len(test_data)}")

    group_order_map = build_group_order_map(args.group_reference_file)
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as handle:
        for item, line in zip(test_data, pred_lines):
            content = content_from_item(item)
            repaired = repair_line(
                line=line,
                content=content,
                group_order_map=group_order_map,
                snap_spans=not args.no_snap_spans,
                dedupe=not args.no_dedupe,
            )
            handle.write(repaired + "\n")

    print(f"Saved post-processed predictions to {output_path}")
    print(f"Loaded multi-group order patterns: {len(group_order_map)}")


if __name__ == "__main__":
    main()
