#!/usr/bin/env python3
"""Majority-vote ensemble for quadruple prediction txt files."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import List, Sequence, Set

from quadruple_utils import Quadruple, format_output, parse_output_text


@dataclass
class Cluster:
    quads: List[Quadruple] = field(default_factory=list)
    files: Set[int] = field(default_factory=set)

    @property
    def votes(self) -> int:
        return len(self.files)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ensemble multiple prediction files.")
    parser.add_argument("--pred_files", nargs="+", required=True, help="Prediction txt files with the same line count.")
    parser.add_argument("--output_file", required=True, help="Output ensembled prediction txt file.")
    parser.add_argument("--min_votes", type=int, default=0, help="Minimum model votes. Default: majority.")
    parser.add_argument("--soft_threshold", type=float, default=0.8, help="Target/argument similarity for clustering.")
    parser.add_argument(
        "--fallback",
        choices=["first", "union", "empty"],
        default="first",
        help="What to output if no cluster reaches min_votes.",
    )
    return parser.parse_args()


def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8-sig") as handle:
        return [line.rstrip("\n") for line in handle]


def same_cluster(a: Quadruple, b: Quadruple, threshold: float) -> bool:
    if a.group_text != b.group_text or a.hateful != b.hateful:
        return False
    target_sim = SequenceMatcher(None, a.target, b.target).ratio()
    arg_sim = SequenceMatcher(None, a.argument, b.argument).ratio()
    return target_sim >= threshold and arg_sim >= threshold


def representative(cluster: Cluster) -> Quadruple:
    exact = Counter((q.target, q.argument, q.group_text, q.hateful) for q in cluster.quads)
    target, argument, group_text, hateful = exact.most_common(1)[0][0]
    groups = [part.strip() for part in group_text.split(",") if part.strip()]
    return Quadruple(target=target, argument=argument, groups=groups, hateful=hateful)


def ensemble_one(lines: Sequence[str], min_votes: int, threshold: float, fallback: str) -> str:
    clusters: List[Cluster] = []
    all_quads: List[Quadruple] = []
    first_quads: List[Quadruple] = []

    for file_idx, line in enumerate(lines):
        quads, _ = parse_output_text(line)
        if file_idx == 0:
            first_quads = quads
        all_quads.extend(quads)
        for quad in quads:
            for cluster in clusters:
                if same_cluster(cluster.quads[0], quad, threshold):
                    cluster.quads.append(quad)
                    cluster.files.add(file_idx)
                    break
            else:
                clusters.append(Cluster(quads=[quad], files={file_idx}))

    selected = [representative(cluster) for cluster in clusters if cluster.votes >= min_votes]
    if not selected:
        if fallback == "first":
            selected = first_quads
        elif fallback == "union":
            selected = [representative(cluster) for cluster in clusters]
        else:
            selected = []

    return format_output(selected)


def main() -> None:
    args = parse_args()
    files = [read_lines(path) for path in args.pred_files]
    lengths = {len(lines) for lines in files}
    if len(lengths) != 1:
        raise ValueError(f"Prediction files have different line counts: {sorted(lengths)}")
    min_votes = args.min_votes or (len(files) // 2 + 1)

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for per_item_lines in zip(*files):
            handle.write(ensemble_one(per_item_lines, min_votes, args.soft_threshold, args.fallback) + "\n")

    print(f"Saved ensembled predictions to {output_path}")
    print(f"Models: {len(files)}; min_votes: {min_votes}; threshold: {args.soft_threshold}")


if __name__ == "__main__":
    main()
