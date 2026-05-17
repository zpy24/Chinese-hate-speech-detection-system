#!/usr/bin/env python3
"""Schema-guided inference with short prompts, lexicon injection and repair."""
from __future__ import annotations

import argparse
from pathlib import Path
import os

from quadruple_utils import (
    SHORT_INSTRUCTION,
    build_model_input,
    content_from_item,
    find_lexicon_matches,
    format_knowledge,
    load_json,
    load_lexicon,
    repair_output,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run schema-aware LoRA inference.")
    parser.add_argument("--base_model", required=True, help="Base model path or name.")
    parser.add_argument("--lora_path", default="", help="LoRA adapter path. Empty means base model only.")
    parser.add_argument("--test_file", required=True, help="Test JSON file.")
    parser.add_argument("--output_file", required=True, help="Final repaired prediction txt file.")
    parser.add_argument("--raw_output_file", default="", help="Optional raw generation txt file.")
    parser.add_argument(
        "--lexicon_path",
        default="STATE-ToxiCN-main/data/annotated lexicon.json",
        help="Chinese hateful slang lexicon JSON file.",
    )
    parser.add_argument("--use_lexicon", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--repair_output", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_terms", type=int, default=4, help="Max lexicon terms per sample.")
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--device_map", default="auto")
    return parser.parse_args()


def normalize_pretrained_path(path_or_repo_id: str) -> str:
    value = str(path_or_repo_id).strip().strip('"').strip("'")
    if os.path.exists(value):
        return value
    if len(value) >= 3 and value[0].isalpha() and value[1] in {"\\", "/"}:
        candidate = value[0] + ":" + value[1:]
        if os.path.exists(candidate):
            print(f"检测到 Windows 路径缺少冒号，已自动修正为: {candidate}")
            return candidate
        raise ValueError(f"模型路径缺少盘符冒号，请改成类似: {value[0]}:{value[1:]}")
    if "\\" in value and not os.path.exists(value):
        raise ValueError(f"模型路径不存在或格式不正确: {value}")
    return value


def build_chat_text(tokenizer, content: str, knowledge: str) -> str:
    messages = [
        {"role": "system", "content": SHORT_INSTRUCTION},
        {"role": "user", "content": build_model_input(content, knowledge)},
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return f"{SHORT_INSTRUCTION}\n\n{build_model_input(content, knowledge)}\n输出："


def main() -> None:
    args = parse_args()
    args.base_model = normalize_pretrained_path(args.base_model)
    try:
        import torch
        from peft import PeftModel
        from tqdm import tqdm
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing runtime dependency. Activate the training environment and install "
            "requirements.txt before running model inference."
        ) from exc

    test_data = load_json(Path(args.test_file))
    if not isinstance(test_data, list):
        raise ValueError(f"{args.test_file} must contain a JSON list.")

    lexicon = load_lexicon(Path(args.lexicon_path)) if args.use_lexicon else []

    print(f"Loading tokenizer: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base model: {args.base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map=args.device_map,
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    if args.lora_path:
        print(f"Loading LoRA adapter: {args.lora_path}")
        model = PeftModel.from_pretrained(model, args.lora_path)
    model.eval()

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = Path(args.raw_output_file) if args.raw_output_file else None
    if raw_path:
        raw_path.parent.mkdir(parents=True, exist_ok=True)

    issue_count = 0
    lexicon_hit_count = 0
    do_sample = args.temperature > 0

    raw_handle = open(raw_path, "w", encoding="utf-8") if raw_path else None
    try:
        with open(output_path, "w", encoding="utf-8") as out_handle:
            for item in tqdm(test_data, desc="Predicting"):
                content = content_from_item(item)
                matches = find_lexicon_matches(content, lexicon, max_terms=args.max_terms)
                lexicon_hit_count += 1 if matches else 0
                knowledge = format_knowledge(matches)
                text_input = build_chat_text(tokenizer, content, knowledge)
                inputs = tokenizer([text_input], return_tensors="pt").to(model.device)

                generate_kwargs = {
                    "max_new_tokens": args.max_new_tokens,
                    "do_sample": do_sample,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": tokenizer.eos_token_id,
                }
                if do_sample:
                    generate_kwargs["temperature"] = args.temperature
                    generate_kwargs["top_p"] = args.top_p

                with torch.no_grad():
                    outputs = model.generate(**inputs, **generate_kwargs)

                generated_ids = outputs[0][inputs.input_ids.shape[1] :]
                response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
                response = response.replace("\n", " ")
                if raw_handle:
                    raw_handle.write(response + "\n")

                if args.repair_output:
                    response, issues = repair_output(response, content)
                    issue_count += 1 if issues else 0
                out_handle.write(response + "\n")
                out_handle.flush()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        if raw_handle:
            raw_handle.close()

    print(f"Saved predictions to {output_path}")
    if raw_path:
        print(f"Saved raw generations to {raw_path}")
    print(f"Lexicon hits: {lexicon_hit_count}/{len(test_data)}")
    print(f"Repaired or normalized lines with issues: {issue_count}/{len(test_data)}")


if __name__ == "__main__":
    main()
