#!/usr/bin/env python3
"""预处理脚本：把原始 JSON 转为 SFT-friendly 的 jsonl 文件。

用法示例：
    python scripts/prepare_data.py --input_dir "数据集" --output_file "data/sft_train.jsonl" --sample 100
"""
import argparse
import json
import os
from pathlib import Path
from typing import List


def parse_output_field(s: str) -> List[dict]:
    # 原始 output 中用 [SEP] 分割多段，用 | 分割字段
    parts = [p.strip() for p in s.split("[SEP]")]
    res = []
    for p in parts:
        if not p:
            continue
        # remove trailing [END]
        p = p.replace("[END]", "").strip()
        segs = [x.strip() for x in p.split("|")]
        # 很多样本是 3 或 4 段，这里松散解析
        if len(segs) >= 4:
            subj, predicate, coarse, fine = segs[0], segs[1], segs[2], segs[3]
        elif len(segs) == 3:
            subj, predicate, coarse = segs
            fine = ""
        else:
            subj = segs[0] if segs else ""
            predicate = segs[1] if len(segs) > 1 else ""
            coarse = segs[2] if len(segs) > 2 else ""
            fine = ""
        res.append({"subj": subj, "pred": predicate, "coarse": coarse, "fine": fine})
    return res


def convert_file(in_path: Path, out_fh, max_samples: int = None):
    ext = in_path.suffix.lower()
    if ext == ".json":
        data = json.load(open(in_path, "r", encoding="utf-8"))
        count = 0
        for item in data:
            content = item.get("content") or item.get("text") or ""
            output = item.get("output") or ""
            parsed = parse_output_field(output)
            # target 可以是原始 output，也可以构造成结构化 JSON 字符串
            target = output.strip()
            out_fh.write(json.dumps({"input": content, "target": target, "meta": {"parsed": parsed}}, ensure_ascii=False) + "\n")
            count += 1
            if max_samples and count >= max_samples:
                break
        return count
    else:
        # 纯文本，每行一个样本 demo
        count = 0
        with open(in_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                # assume pipe separated in demo.txt
                out_fh.write(json.dumps({"input": line, "target": ""}, ensure_ascii=False) + "\n")
                count += 1
                if max_samples and count >= max_samples:
                    break
        return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--sample", type=int, default=0, help="如果>0则只输出该数量样本（用于快速调试）")
    args = ap.parse_args()

    inp = Path(args.input_dir)
    outp = Path(args.output_file)
    outp.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(outp, "w", encoding="utf-8") as out_fh:
        for fname in sorted(os.listdir(inp)):
            if args.sample and written >= args.sample:
                break
            path = inp / fname
            if path.suffix.lower() not in {".json", ".txt"}:
                continue
            written += convert_file(path, out_fh, max_samples=(args.sample - written) if args.sample else None)

    print(f"Wrote {written} samples to {outp}")


if __name__ == "__main__":
    main()
