"""Shared utilities for schema-aware Chinese hate speech quadruple extraction.

The project output format is:
    target | argument | group | hateful [SEP] ... [END]

`group` can be a single label or a comma-separated multi-label value drawn from
Region, Racism, Sexism, LGBTQ and others. For non-hate quadruples it is
normalized to non-hate.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from difflib import SequenceMatcher
from typing import Iterable, List, Optional, Sequence, Tuple


GROUP_ORDER = ["Region", "Racism", "Sexism", "LGBTQ", "others"]
ALL_GROUPS = GROUP_ORDER + ["non-hate"]
GROUP_RANK = {label: idx for idx, label in enumerate(ALL_GROUPS)}

SHORT_INSTRUCTION = (
    "从中文评论中抽取仇恨言论四元组。每个四元组格式为："
    "评论对象 | 论点 | 目标群体 | 是否仇恨。"
    "目标群体从 Region, Racism, Sexism, LGBTQ, others 中选择；"
    "若不是仇恨则目标群体和是否仇恨均为 non-hate。"
    "同一四元组可包含多个目标群体，用英文逗号和空格连接，并按"
    " Region, Racism, Sexism, LGBTQ, others 顺序排列。"
    "多个四元组用 [SEP] 分隔，末尾加 [END]。只输出结果。"
)


@dataclass
class Quadruple:
    target: str
    argument: str
    groups: List[str]
    hateful: str

    @property
    def group_text(self) -> str:
        return format_group_text(self.groups, self.hateful)

    def to_output_text(self) -> str:
        target = clean_span(self.target) or "NULL"
        argument = clean_span(self.argument) or "NULL"
        return f"{target} | {argument} | {self.group_text} | {self.hateful}"


def clean_span(value: object) -> str:
    """Normalize whitespace without changing the span text itself."""
    text = "" if value is None else str(value)
    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_hateful(value: object) -> Tuple[str, List[str]]:
    issues: List[str] = []
    text = clean_span(value)
    lowered = text.lower().replace("_", "-").replace(" ", "")
    if lowered in {"hate", "hateful", "1", "yes", "true"}:
        return "hate", issues
    if lowered in {"non-hate", "nonhate", "not-hate", "0", "no", "false"}:
        return "non-hate", issues
    issues.append(f"unknown_hateful:{text}")
    return "non-hate", issues


def normalize_groups(value: object, hateful: Optional[str] = None) -> Tuple[List[str], List[str]]:
    """Normalize a group field to a canonical single/multi-label list."""
    issues: List[str] = []
    text = clean_span(value)
    if not text:
        issues.append("empty_group")
        return ["non-hate"] if hateful == "non-hate" else ["others"], issues

    aliases = {
        "region": "Region",
        "regional": "Region",
        "地域": "Region",
        "地域歧视": "Region",
        "racism": "Racism",
        "race": "Racism",
        "racial": "Racism",
        "种族": "Racism",
        "种族歧视": "Racism",
        "sexism": "Sexism",
        "sexis": "Sexism",
        "gender": "Sexism",
        "性别": "Sexism",
        "性别歧视": "Sexism",
        "lgbtq": "LGBTQ",
        "lgbt": "LGBTQ",
        "同性恋": "LGBTQ",
        "others": "others",
        "other": "others",
        "其他": "others",
        "non-hate": "non-hate",
        "nonhate": "non-hate",
        "non_hate": "non-hate",
    }

    raw_parts = re.split(r"[,，、/;；]+|\s+and\s+|\s*&\s*", text)
    labels: List[str] = []
    seen = set()
    for part in raw_parts:
        key = clean_span(part).lower().replace("_", "-")
        if not key:
            continue
        label = aliases.get(key)
        if label is None:
            issues.append(f"unknown_group:{part}")
            continue
        if label not in seen:
            labels.append(label)
            seen.add(label)

    if hateful == "non-hate":
        if labels and labels != ["non-hate"]:
            issues.append("non_hate_quad_with_hate_group")
        return ["non-hate"], issues

    if "non-hate" in labels and len(labels) > 1:
        labels = [label for label in labels if label != "non-hate"]
        issues.append("dropped_non_hate_from_hate_group")

    if not labels or labels == ["non-hate"]:
        issues.append("missing_hate_group")
        labels = ["others"] if hateful == "hate" else ["non-hate"]

    return labels, issues


def format_group_text(groups: Sequence[str], hateful: str) -> str:
    if hateful == "non-hate":
        return "non-hate"
    clean_groups: List[str] = []
    seen = set()
    for group in groups:
        if group in GROUP_ORDER and group not in seen:
            clean_groups.append(group)
            seen.add(group)
    if not clean_groups:
        clean_groups = ["others"]
    return ", ".join(clean_groups)


def parse_output_text(output: str) -> Tuple[List[Quadruple], List[str]]:
    """Parse and normalize an output string.

    The parser is forgiving: if a generated argument accidentally contains "|",
    the first field is treated as target and the last two fields as group/hateful.
    """
    issues: List[str] = []
    text = clean_generation_text(output)
    if not text:
        return [], ["empty_output"]

    if "[END]" in text:
        text = text.split("[END]", 1)[0]
    else:
        issues.append("missing_end")

    quads: List[Quadruple] = []
    for idx, part in enumerate(text.split("[SEP]"), start=1):
        part = clean_span(part)
        if not part:
            continue

        fields = [clean_span(field) for field in part.split("|")]
        fields = [field for field in fields if field != ""]
        if len(fields) < 4:
            issues.append(f"quad_{idx}_too_few_fields:{len(fields)}")
            continue
        if len(fields) > 4:
            issues.append(f"quad_{idx}_too_many_fields:{len(fields)}")
            target = fields[0]
            argument = " | ".join(fields[1:-2])
            group_text = fields[-2]
            hateful_text = fields[-1]
        else:
            target, argument, group_text, hateful_text = fields

        hateful, hateful_issues = normalize_hateful(hateful_text)
        groups, group_issues = normalize_groups(group_text, hateful)
        issues.extend(f"quad_{idx}_{issue}" for issue in hateful_issues + group_issues)
        quads.append(Quadruple(target=target, argument=argument, groups=groups, hateful=hateful))

    return quads, issues


def format_output(quads: Sequence[Quadruple]) -> str:
    if not quads:
        return "NULL | NULL | non-hate | non-hate [END]"
    return " [SEP] ".join(quad.to_output_text() for quad in quads) + " [END]"


def normalize_output_text(output: str) -> Tuple[str, List[str]]:
    quads, issues = parse_output_text(output)
    return format_output(quads), issues


def repair_output(output: str, content: str = "") -> Tuple[str, List[str]]:
    """Repair a generated line into the required submission format."""
    normalized, issues = normalize_output_text(output)
    if normalized == "NULL | NULL | non-hate | non-hate [END]" and content:
        span = clean_span(content)[:64] or "NULL"
        normalized = f"{span} | {span} | non-hate | non-hate [END]"
        issues.append("fallback_from_content")
    return normalized, issues


def snap_span_to_content(span: str, content: str, min_similarity: float = 0.58) -> str:
    """Map a generated target/argument back to the closest original substring.

    The official soft metric tolerates fuzzy target/argument spans, but the hard
    metric requires exact strings. In this dataset almost all annotated target and
    argument spans are copied from the source comment, so snapping small generation
    deviations back to the source text often helps without changing the label.
    """
    span = clean_span(span)
    content = clean_span(content)
    if not span or span == "NULL" or not content:
        return span or "NULL"
    if span in content:
        return span

    stripped = span.strip("：:，,。.!！?？;；、\"'“”‘’（）()[]【】<>《》 ")
    if stripped and stripped in content:
        return stripped

    target_len = len(stripped or span)
    if target_len == 0:
        return span

    min_len = max(1, int(target_len * 0.55))
    max_len = min(len(content), max(target_len + 4, int(target_len * 1.45)))
    best_text = span
    best_score = 0.0
    query = stripped or span
    for length in range(min_len, max_len + 1):
        for start in range(0, len(content) - length + 1):
            candidate = content[start : start + length]
            score = SequenceMatcher(None, query, candidate).ratio()
            if score > best_score:
                best_score = score
                best_text = candidate

    if best_score >= min_similarity:
        return best_text
    return span


def clean_generation_text(output: str) -> str:
    text = clean_span(output)
    text = re.sub(r"^```(?:text|json)?", "", text).strip()
    text = text.removesuffix("```").strip()
    for marker in ("最终预测：", "最终答案：", "输出：", "结果：", "答案："):
        if marker in text:
            text = text.split(marker)[-1].strip()
    return text.replace("\\n", " ")


def content_from_item(item: dict) -> str:
    return clean_span(item.get("input") or item.get("content") or item.get("text") or "")


def output_from_state_item(item: dict) -> str:
    """Build project output text from STATE-style Q1 Target fields if present."""
    parts: List[str] = []
    for idx in range(1, 10):
        target_key = f"Q{idx} Target"
        if target_key not in item:
            continue
        target = item.get(target_key, "")
        argument = item.get(f"Q{idx} Argument", "")
        group = item.get(f"Q{idx} Group", "")
        hateful = item.get(f"Q{idx} hateful", "")
        parts.append(f"{target} | {argument} | {group} | {hateful}")
    return " [SEP] ".join(parts) + (" [END]" if parts else "")


def output_from_item(item: dict) -> str:
    return clean_span(item.get("output") or output_from_state_item(item))


def load_json(path: Path) -> object:
    with open(path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def load_lexicon(path: Optional[Path]) -> List[dict]:
    if not path or not path.exists():
        return []
    data = load_json(path)
    terms = data.get("terms", data if isinstance(data, list) else [])
    return [term for term in terms if term.get("term")]


def find_lexicon_matches(content: str, lexicon: Sequence[dict], max_terms: int = 6) -> List[dict]:
    if not content or not lexicon:
        return []
    lowered = content.lower()
    matches = []
    seen = set()
    for entry in lexicon:
        term = clean_span(entry.get("term", ""))
        if not term or term in seen:
            continue
        if term.lower() in lowered:
            matches.append(entry)
            seen.add(term)
    matches.sort(key=lambda item: (-len(clean_span(item.get("term", ""))), clean_span(item.get("term", ""))))
    selected = []
    selected_terms: List[str] = []
    for entry in matches:
        term = clean_span(entry.get("term", ""))
        if any(term in kept for kept in selected_terms):
            continue
        selected.append(entry)
        selected_terms.append(term)
        if len(selected) >= max_terms:
            break
    return selected


def format_knowledge(matches: Sequence[dict]) -> str:
    if not matches:
        return ""
    lines = ["相关隐式词知识："]
    for entry in matches:
        term = clean_span(entry.get("term", ""))
        category = clean_span(entry.get("category", ""))
        definition = clean_span(entry.get("definition", ""))
        if definition:
            lines.append(f"- {term}：{category}；{definition}")
        else:
            lines.append(f"- {term}：{category}")
    return "\n".join(lines)


def build_model_input(content: str, knowledge: str = "") -> str:
    content = clean_span(content)
    if knowledge:
        return f"评论：{content}\n{knowledge}"
    return f"评论：{content}"


def iter_issue_counts(issue_lists: Iterable[Sequence[str]]) -> dict:
    counts: dict[str, int] = {}
    for issues in issue_lists:
        for issue in issues:
            key = issue.split(":", 1)[0]
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
