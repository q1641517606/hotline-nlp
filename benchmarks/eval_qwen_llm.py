"""Phase 2 (Cross-Paradigm): Qwen2.5-7B-Instruct Zero-shot & QLoRA evaluation script."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


SYSTEM_PROMPT_TEMPLATE = """你是物流呼叫中心热线机器人的意图分类专家。
请根据用户输入的话术，从以下候选意图中选择最匹配的一个，并严格输出 JSON 格式：{{"label": "<意图名称>"}}。
候选意图列表：
{labels}
只输出 JSON，不要包含任何额外解释。"""


def parse_llm_label(raw_output: str, valid_labels: set[str]) -> tuple[str, bool]:
    """Parse JSON label from LLM output; returns (label, is_valid_json)."""
    cleaned = raw_output.strip()
    if "```" in cleaned:
        parts = cleaned.split("```")
        cleaned = parts[1].lstrip("json").strip() if len(parts) >= 2 else cleaned
    try:
        data = json.loads(cleaned)
        label = str(data.get("label", "")).strip()
        if label in valid_labels:
            return label, True
        return "Unknown", True
    except Exception:
        # Fallback substring match
        for lbl in valid_labels:
            if lbl in raw_output:
                return lbl, False
        return "Unknown", False


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Qwen2.5-7B-Instruct Zero-shot or QLoRA adapter.")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--adapter-path", type=str, default=None, help="Optional QLoRA PEFT adapter path")
    parser.add_argument("--test-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, default=Path("outputs/qwen_eval.json"))
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()

    import torch
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = load_jsonl(args.test_file)[: args.max_samples]
    labels = sorted({r["label"] for r in rows})
    valid_labels = set(labels)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(labels="\n".join(f"- {lbl}" for lbl in labels))

    bnb_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        if args.load_in_4bit
        else None
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_path)

    model.eval()
    y_true: list[str] = []
    y_pred: list[str] = []
    valid_json_count = 0
    latencies_ms: list[float] = []

    for row in rows:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": row["text"]},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([prompt], return_tensors="pt").to(model.device)

        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        gen_text = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        pred_label, is_json = parse_llm_label(gen_text, valid_labels)
        if is_json:
            valid_json_count += 1
        y_true.append(row["label"])
        y_pred.append(pred_label)

    report = {
        "model_name": args.model_name,
        "adapter_path": args.adapter_path,
        "num_samples": len(rows),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "json_valid_rate": round(valid_json_count / max(len(rows), 1), 4),
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "latency_p99_ms": round(float(np.percentile(latencies_ms, 99)), 2),
    }

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
