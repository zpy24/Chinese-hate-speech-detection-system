#!/usr/bin/env python3
"""Build normalized short-instruction SFT data for quadruple extraction.

Examples:
    python scripts/build_schema_data.py \
        --input_file "数据集/train_augmented_instruction.json" \
        --output_file "数据集/train_schema_short.json"

    python scripts/build_schema_data.py \
        --input_file "数据集/train_augmented_instruction.json" \
        --output_file "数据集/train_schema_lexicon.json" \
        --use_lexicon
"""
from __future__ import annotations

import argparse
from pathlib import Path

from quadruple_utils import (
    SHORT_INSTRUCTION,
    build_model_input,
    content_from_item,
    find_lexicon_matches,
    format_knowledge,
    iter_issue_counts,
    load_json,
    load_lexicon,
    normalize_output_text,
    output_from_item,
    parse_output_text,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build schema-normalized SFT data.")
    parser.add_argument("--input_file", required=True, help="Source JSON file.")
    parser.add_argument("--output_file", required=True, help="Output Alpaca-style JSON file.")
    parser.add_argument(
        "--lexicon_path",
        default="STATE-ToxiCN-main/data/annotated lexicon.json",
        help="Chinese hateful slang lexicon JSON file.",
    )
    parser.add_argument("--use_lexicon", action="store_true", help="Inject matched slang knowledge.")
    parser.add_argument("--max_terms", type=int, default=4, help="Max lexicon terms per sample.")
    parser.add_argument("--drop_invalid", action="store_true", help="Drop samples whose output cannot be parsed.")
    parser.add_argument("--sample", type=int, default=0, help="Only process the first N samples.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_file)
    output_path = Path(args.output_file)
    source = load_json(input_path)
    if not isinstance(source, list):
        raise ValueError(f"{input_path} must contain a JSON list.")

    lexicon = load_lexicon(Path(args.lexicon_path)) if args.use_lexicon else []
    records = []
    issue_lists = []
    samples_in = 0
    samples_skipped = 0
    total_quads = 0
    multi_group_quads = 0
    lexicon_hits = 0

    for item in source[: args.sample or None]:
        samples_in += 1
        content = content_from_item(item)
        raw_output = output_from_item(item)
        quads, issues = parse_output_text(raw_output)
        if args.drop_invalid and not quads:
            samples_skipped += 1
            issue_lists.append(issues)
            continue

        normalized_output, normalized_issues = normalize_output_text(raw_output)
        issues = issues + normalized_issues
        issue_lists.append(issues)
        total_quads += len(quads)
        multi_group_quads += sum(1 for quad in quads if quad.hateful == "hate" and len(quad.groups) > 1)

        knowledge = ""
        if args.use_lexicon:
            matches = find_lexicon_matches(content, lexicon, max_terms=args.max_terms)
            lexicon_hits += 1 if matches else 0
            knowledge = format_knowledge(matches)

        records.append(
            {
                "instruction": SHORT_INSTRUCTION,
                "input": build_model_input(content, knowledge),
                "output": normalized_output,
            }
        )

    write_json(output_path, records)
    stats = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "samples_in": samples_in,
        "samples_out": len(records),
        "samples_skipped": samples_skipped,
        "total_quads": total_quads,
        "multi_group_quads": multi_group_quads,
        "use_lexicon": args.use_lexicon,
        "lexicon_hits": lexicon_hits,
        "issue_counts": iter_issue_counts(issue_lists),
    }
    stats_path = output_path.with_suffix(output_path.suffix + ".stats.json")
    write_json(stats_path, stats)

    print(f"Wrote {len(records)} samples to {output_path}")
    print(f"Wrote stats to {stats_path}")
    print(f"Quadruples: {total_quads}; multi-group: {multi_group_quads}; lexicon hits: {lexicon_hits}")


if __name__ == "__main__":
    main()
