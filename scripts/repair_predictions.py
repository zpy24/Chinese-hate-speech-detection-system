#!/usr/bin/env python3
"""Repair model prediction files into the required quadruple format."""
from __future__ import annotations

import argparse
from pathlib import Path

from quadruple_utils import content_from_item, iter_issue_counts, load_json, repair_output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repair prediction text lines.")
    parser.add_argument("--input_file", required=True, help="Raw prediction txt file.")
    parser.add_argument("--output_file", required=True, help="Repaired prediction txt file.")
    parser.add_argument("--test_file", default="", help="Optional test JSON for fallback content.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_file)
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = input_path.read_text(encoding="utf-8").splitlines()
    test_data = []
    if args.test_file:
        test_data = load_json(Path(args.test_file))
        if not isinstance(test_data, list):
            raise ValueError(f"{args.test_file} must contain a JSON list.")

    issue_lists = []
    with open(output_path, "w", encoding="utf-8") as handle:
        for idx, line in enumerate(lines):
            content = content_from_item(test_data[idx]) if idx < len(test_data) else ""
            repaired, issues = repair_output(line, content)
            issue_lists.append(issues)
            handle.write(repaired + "\n")

    print(f"Repaired {len(lines)} lines to {output_path}")
    print("Issue counts:")
    for name, count in iter_issue_counts(issue_lists).items():
        print(f"  {name}: {count}")


if __name__ == "__main__":
    main()
