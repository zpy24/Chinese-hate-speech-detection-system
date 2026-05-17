#!/usr/bin/env python3
"""Build one schema SFT file from multiple labeled JSON sources."""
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
    parser = argparse.ArgumentParser(description="Build mixed schema-normalized SFT data.")
    parser.add_argument("--input_files", nargs="+", required=True, help="Labeled JSON files to merge.")
    parser.add_argument("--output_file", required=True, help="Output Alpaca-style JSON file.")
    parser.add_argument(
        "--dedupe_by",
        choices=["content", "content_output", "none"],
        default="content_output",
        help="How to remove duplicates after merging.",
    )
    parser.add_argument(
        "--lexicon_path",
        default="STATE-ToxiCN-main/data/annotated lexicon.json",
        help="Chinese hateful slang lexicon JSON file.",
    )
    parser.add_argument("--use_lexicon", action="store_true", help="Inject matched slang knowledge.")
    parser.add_argument("--max_terms", type=int, default=4, help="Max lexicon terms per sample.")
    parser.add_argument("--keep_invalid", action="store_true", help="Keep samples with parse/normalization issues.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lexicon = load_lexicon(Path(args.lexicon_path)) if args.use_lexicon else []
    records = []
    seen = set()
    issue_lists = []
    samples_in = 0
    samples_skipped = 0
    total_quads = 0
    multi_group_quads = 0
    lexicon_hits = 0

    for raw_path in args.input_files:
        path = Path(raw_path)
        source = load_json(path)
        if not isinstance(source, list):
            raise ValueError(f"{path} must contain a JSON list.")

        for item in source:
            samples_in += 1
            content = content_from_item(item)
            raw_output = output_from_item(item)
            if not content or not raw_output:
                samples_skipped += 1
                continue

            dedupe_key = None
            if args.dedupe_by == "content":
                dedupe_key = content
            elif args.dedupe_by == "content_output":
                dedupe_key = (content, raw_output)
            if dedupe_key is not None and dedupe_key in seen:
                samples_skipped += 1
                continue
            if dedupe_key is not None:
                seen.add(dedupe_key)

            quads, issues = parse_output_text(raw_output)
            normalized_output, normalized_issues = normalize_output_text(raw_output)
            issues = issues + normalized_issues
            issue_lists.append(issues)
            if issues and not args.keep_invalid:
                samples_skipped += 1
                continue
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

    output_path = Path(args.output_file)
    write_json(output_path, records)
    stats = {
        "input_files": args.input_files,
        "output_file": str(output_path),
        "samples_in": samples_in,
        "samples_out": len(records),
        "samples_skipped": samples_skipped,
        "dedupe_by": args.dedupe_by,
        "total_quads": total_quads,
        "multi_group_quads": multi_group_quads,
        "use_lexicon": args.use_lexicon,
        "lexicon_hits": lexicon_hits,
        "issue_counts": iter_issue_counts(issue_lists),
    }
    write_json(output_path.with_suffix(output_path.suffix + ".stats.json"), stats)

    print(f"Wrote {len(records)} samples to {output_path}")
    print(f"Skipped {samples_skipped}/{samples_in} samples by filtering/deduplication")
    print(f"Quadruples: {total_quads}; multi-group: {multi_group_quads}; lexicon hits: {lexicon_hits}")


if __name__ == "__main__":
    main()
